"""Run a bounded research and verification loop for a revenue comparison."""

import argparse
import os
from pathlib import Path
from typing import TypedDict

import psycopg
import torch
import yaml
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row

from answer import load_generator
from comparison import Revenue, calculate_growth, print_comparison, statement_candidates, verify_revenue
from embed import load_model
from retrieval import hybrid_search, search


Scope = tuple[str, int]
MAX_PASSES = 2
INITIAL_TOP_K = 5


class ComparisonState(TypedDict):
    question: str
    pending: list[Scope]
    hits: list[dict]
    verified: dict[Scope, Revenue]
    passes: int


def choose_search(question, tokenizer, model):
    """Use Qwen to choose one of two allowed search tools."""
    messages = [
        {'role': 'system', 'content': (
            'Choose a search tool for a question about SEC filings. '
            'A: semantic search for paraphrases and conceptual questions. '
            'B: hybrid search for exact accounting terms and semantic matches. '
            'Choose A or B. Output one letter.'
        )},
        {'role': 'user', 'content': question.replace('<|', '< |')},
    ]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                          tokenize=True, return_dict=True, return_tensors='pt')
    options = [tokenizer.encode(letter, add_special_tokens=False) for letter in ('A', 'B')]
    if any(len(tokens) != 1 for tokens in options):
        raise ValueError('Expected each search choice to be one token')
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, [tokens[0] for tokens in options]]
    return ('vector', 'hybrid')[logits.argmax().item()]


def build_workflow(search_scopes, search_statements):
    def researcher(state):
        if state['passes'] == 0:
            tool, hits = search_scopes(state['question'], state['pending'])
        else:
            tool, hits = 'consolidated statement search', search_statements(state['pending'])
        print(f"Researcher pass {state['passes'] + 1}: {tool}, {len(hits)} passages", flush=True)
        return {'hits': hits, 'passes': state['passes'] + 1}

    def verifier(state):
        found = verify_revenue(state['hits'])
        verified = dict(state['verified'])
        pending = []
        for scope in state['pending']:
            if scope in found:
                verified[scope] = found[scope]
            else:
                pending.append(scope)
        if pending:
            missing = ', '.join(f'{ticker} FY{year}' for ticker, year in pending)
            print(f'Verifier still needs: {missing}', flush=True)
        else:
            print('Verifier accepted all four cited values.', flush=True)
        return {'verified': verified, 'pending': pending}

    def route(state):
        if state['pending'] and state['passes'] < MAX_PASSES:
            return 'retry'
        return 'finish'

    return (
        StateGraph(ComparisonState)
        .add_node('researcher', researcher)
        .add_node('verifier', verifier)
        .add_edge(START, 'researcher')
        .add_edge('researcher', 'verifier')
        .add_conditional_edges('verifier', route, {'retry': 'researcher', 'finish': END})
        .compile()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tickers', nargs=2, type=str.upper, metavar='TICKER')
    parser.add_argument('--from-year', type=int, required=True)
    parser.add_argument('--to-year', type=int, required=True)
    args = parser.parse_args()
    if args.tickers[0] == args.tickers[1] or args.from_year >= args.to_year:
        parser.error('Provide two different tickers and an earlier start year')
    dsn = os.environ.get('FINRAG_DATABASE_URL')
    if not dsn:
        parser.error('Set FINRAG_DATABASE_URL to your FinRaG PostgreSQL connection URL')

    config = yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))
    settings = config['embedding']
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = load_model(settings)
    tokenizer, model = load_generator(config['generation'])
    question = (f"Compare consolidated annual revenue for {' and '.join(args.tickers)} "
                f'from fiscal {args.from_year} to fiscal {args.to_year}.')
    pending = [(ticker, year) for ticker in args.tickers for year in (args.from_year, args.to_year)]

    try:
        with psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row) as connection:
            connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            connection.execute('SET LOCAL hnsw.iterative_scan = strict_order')

            def search_scopes(question, scopes):
                mode = choose_search(question, tokenizer, model)
                queries = [f'What was the total annual revenue for {ticker} in fiscal {year}?'
                           for ticker, year in scopes]
                vectors = encoder.encode(queries, normalize_embeddings=True)
                hits = []
                for (ticker, year), query, vector in zip(scopes, queries, vectors):
                    filters = {'limit': INITIAL_TOP_K, 'ticker': ticker, 'year': year}
                    if mode == 'hybrid':
                        hits.extend(hybrid_search(connection, query, vector, settings, **filters))
                    else:
                        hits.extend(search(connection, vector, settings, **filters))
                return mode, hits

            def search_statements(scopes):
                return [row for ticker, year in scopes
                        for row in statement_candidates(connection, [ticker], [year])]

            workflow = build_workflow(search_scopes, search_statements)
            result = workflow.invoke({'question': question, 'pending': pending, 'hits': [],
                                      'verified': {}, 'passes': 0})
        comparisons = calculate_growth(result['verified'], args.tickers, args.from_year, args.to_year)
    except ValueError as error:
        parser.exit(1, f'{error}\n')
    print_comparison(comparisons, args.from_year, args.to_year)


if __name__ == '__main__':
    main()
