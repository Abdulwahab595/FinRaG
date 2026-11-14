"""Load DVC-versioned filing embeddings and search them with pgvector."""

import argparse
import hashlib
import io
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import psycopg
import yaml
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

CHUNKS = 'data/processed/filing_chunks.jsonl'
EMBEDDINGS = 'data/processed/filing_embeddings.npz'
DIMENSIONS = 384
MODEL_FIELDS = ('model_id', 'revision', 'max_seq_length')
HYBRID_CANDIDATES = 20
RRF_OFFSET = 20


def read_dataset(settings):
    stages = yaml.safe_load(Path('dvc.lock').read_text(encoding='utf-8'))['stages']
    artifacts = {}
    for name, entries in ((CHUNKS, stages['embed']['deps']), (EMBEDDINGS, stages['embed']['outs'])):
        expected = next(entry['md5'] for entry in entries if entry['path'] == name)
        artifacts[name] = Path(name).read_bytes()
        if hashlib.md5(artifacts[name]).hexdigest() != expected:
            raise ValueError(f'{name} differs from the embedding run in dvc.lock. Run dvc repro embed.')

    chunks = [json.loads(line) for line in artifacts[CHUNKS].decode('utf-8').split('\n') if line]
    with np.load(io.BytesIO(artifacts[EMBEDDINGS]), allow_pickle=False) as archive:
        if archive['chunk_ids'].tolist() != [chunk['chunk_id'] for chunk in chunks]:
            raise ValueError('The embedding IDs do not match the filing chunks')
        model = (archive['model_id'].item(), archive['model_revision'].item(),
                 archive['max_seq_length'].item())
        if model != tuple(settings[field] for field in MODEL_FIELDS):
            raise ValueError('The archive uses different model settings. Run dvc repro embed.')
        vectors = archive['vectors']
    if not chunks or vectors.shape != (len(chunks), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError('Expected one finite 384-dimensional vector per chunk')
    return chunks, vectors


def index_chunks(connection, settings):
    chunks, vectors = read_dataset(settings)
    # Serialize rebuilds, including the first run that creates the tables.
    connection.execute("SELECT pg_advisory_xact_lock(hashtext('finrag:index'))")
    connection.execute('CREATE EXTENSION IF NOT EXISTS vector')
    register_vector(connection)
    connection.execute('''
        CREATE TABLE IF NOT EXISTS finrag_chunks (
            chunk_id text PRIMARY KEY,
            ticker text NOT NULL,
            fiscal_year integer NOT NULL,
            text text NOT NULL,
            citation_url text NOT NULL,
            embedding vector(384) NOT NULL
        )
    ''')
    connection.execute('''
        CREATE TABLE IF NOT EXISTS finrag_embedding_model (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            model_id text NOT NULL,
            revision text NOT NULL,
            max_seq_length integer NOT NULL
        )
    ''')
    # Replace the complete corpus and its model metadata in one transaction.
    connection.execute('DELETE FROM finrag_chunks')
    with connection.cursor().copy('''
        COPY finrag_chunks (chunk_id, ticker, fiscal_year, text, citation_url, embedding) FROM STDIN
    ''') as copy:
        for chunk, vector in zip(chunks, vectors):
            copy.write_row((chunk['chunk_id'], chunk['ticker'], int(chunk['fiscal_year']),
                            chunk['text'], chunk['citation_url'], vector))
    connection.execute('''
        INSERT INTO finrag_embedding_model (model_id, revision, max_seq_length) VALUES (%s, %s, %s)
        ON CONFLICT (singleton) DO UPDATE SET
            model_id = excluded.model_id, revision = excluded.revision,
            max_seq_length = excluded.max_seq_length
    ''', tuple(settings[field] for field in MODEL_FIELDS))
    connection.execute('''
        CREATE INDEX IF NOT EXISTS finrag_chunks_cosine_idx
        ON finrag_chunks USING hnsw (embedding vector_cosine_ops)
    ''')
    connection.execute('''
        CREATE INDEX IF NOT EXISTS finrag_chunks_text_idx
        ON finrag_chunks USING gin (to_tsvector('english', text))
    ''')
    connection.execute('ANALYZE finrag_chunks')
    return len(chunks)


def search(connection, vector, settings, *, limit, ticker=None, year=None):
    register_vector(connection)
    # A single query reads the model identity and results from the same database snapshot.
    rows = connection.execute('''
        SELECT hit.chunk_id, hit.ticker, hit.fiscal_year, hit.text, hit.citation_url,
               1 - hit.distance AS similarity,
               model.model_id, model.revision, model.max_seq_length
        FROM finrag_embedding_model AS model
        LEFT JOIN LATERAL (
            SELECT chunk_id, ticker, fiscal_year, text, citation_url, embedding <=> %(vector)s AS distance
            FROM finrag_chunks
            WHERE (%(ticker)s::text IS NULL OR ticker = %(ticker)s)
              AND (%(year)s::integer IS NULL OR fiscal_year = %(year)s)
              AND model.model_id = %(model_id)s AND model.revision = %(revision)s
              AND model.max_seq_length = %(max_seq_length)s
            ORDER BY distance
            LIMIT %(limit)s
        ) AS hit ON true
        ORDER BY hit.distance, hit.chunk_id
    ''', {'vector': vector, 'ticker': ticker, 'year': year, 'limit': limit,
          **{field: settings[field] for field in MODEL_FIELDS}}).fetchall()
    if not rows or any(rows[0][field] != settings[field] for field in MODEL_FIELDS):
        raise ValueError('The database uses different model settings. Run python retrieval.py index.')
    return [row for row in rows if row['chunk_id'] is not None]


def keyword_search(connection, question, *, limit, ticker=None, year=None):
    if year is not None:
        # The filing-year filter already applies this part of the question.
        question = re.sub(rf'\b(?:FY\s*)?{year}\b', '', question, flags=re.IGNORECASE)
    return connection.execute('''
        WITH query AS (
            SELECT string_agg(quote_literal(term), ' | ')::tsquery AS terms
            FROM unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS terms(term)
        )
        SELECT chunk_id, ticker, fiscal_year, text, citation_url
        FROM finrag_chunks CROSS JOIN query
        WHERE to_tsvector('english', text) @@ query.terms
          AND (%(ticker)s::text IS NULL OR ticker = %(ticker)s)
          AND (%(year)s::integer IS NULL OR fiscal_year = %(year)s)
        ORDER BY (
            ts_rank_cd(to_tsvector('english', text), query.terms)
            + CASE WHEN chunk_id ~ '-r[0-9]+$' THEN
                ts_rank_cd(to_tsvector('english', split_part(split_part(text, chr(10), -1), ' | ', 1)),
                           query.terms)
              ELSE 0 END
        ) DESC, chunk_id
        LIMIT %(limit)s
    ''', {'question': question, 'ticker': ticker, 'year': year, 'limit': limit}).fetchall()


def fuse_rankings(rankings, limit):
    scores = defaultdict(float)
    passages = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit['chunk_id']
            passages.setdefault(chunk_id, hit)
            scores[chunk_id] += 1 / (RRF_OFFSET + rank)
    ordered_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [{**passages[chunk_id], 'rrf_score': scores[chunk_id]} for chunk_id in ordered_ids[:limit]]


def hybrid_search(connection, question, vector, settings, *, limit, ticker=None, year=None):
    """Fuse semantic and keyword rankings from the caller's database snapshot."""
    candidates = max(limit, HYBRID_CANDIDATES)
    semantic = search(connection, vector, settings, limit=candidates, ticker=ticker, year=year)
    keywords = keyword_search(connection, question, limit=candidates, ticker=ticker, year=year)
    return fuse_rankings((semantic, keywords), limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('index', help='Load the current DVC dataset into PostgreSQL')
    search_parser = commands.add_parser('search', help='Find filing passages for a question')
    answer_parser = commands.add_parser('answer', help='Generate a cited answer from filing passages')
    compare_parser = commands.add_parser('compare', help='Compare annual revenue for two companies')
    compare_parser.add_argument('tickers', nargs=2, type=str.upper, metavar='TICKER')
    compare_parser.add_argument('--from-year', type=int, required=True)
    compare_parser.add_argument('--to-year', type=int, required=True)
    for query in (search_parser, answer_parser):
        query.add_argument('question')
        query.add_argument('--ticker', type=str.upper)
        query.add_argument('--year', type=int, help='Fiscal year of the filing')
        query.add_argument('--top-k', type=int, default=1 if query is answer_parser else 5)
        query.add_argument('--mode', choices=('vector', 'hybrid'), default='vector')
    args = parser.parse_args()

    dsn = os.environ.get('FINRAG_DATABASE_URL')
    if not dsn:
        parser.error('Set FINRAG_DATABASE_URL to your FinRaG PostgreSQL connection URL')

    if args.command == 'compare':
        from comparison import compare_revenue, print_comparison

        if args.tickers[0] == args.tickers[1] or args.from_year >= args.to_year:
            compare_parser.error('Provide two different tickers and an earlier start year')
        try:
            with psycopg.connect(dsn, connect_timeout=5) as connection:
                comparisons = compare_revenue(connection, args.tickers, args.from_year, args.to_year)
        except ValueError as error:
            compare_parser.exit(1, f'{error}\n')
        print_comparison(comparisons, args.from_year, args.to_year)
        return

    config = yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))
    settings = config['embedding']

    if args.command == 'index':
        with psycopg.connect(dsn, connect_timeout=5) as connection:
            count = index_chunks(connection, settings)
        print(f'Indexed {count} filing chunks in PostgreSQL.')
        return

    query = answer_parser if args.command == 'answer' else search_parser
    max_hits = 10 if args.command == 'answer' else 100
    if not args.question.strip() or not 1 <= args.top_k <= max_hits:
        query.error(f'Provide a question and a top-k from 1 to {max_hits}')
    import torch
    from embed import load_model

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(settings)
    if len(model.tokenizer(args.question, truncation=False)['input_ids']) > model.max_seq_length:
        query.error(f'The question exceeds the {model.max_seq_length}-token limit')
    vector = model.encode(args.question, normalize_embeddings=True)
    with psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row) as connection:
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        connection.execute('SET LOCAL hnsw.iterative_scan = strict_order')
        filters = {'limit': args.top_k, 'ticker': args.ticker, 'year': args.year}
        if args.mode == 'hybrid':
            hits = hybrid_search(connection, args.question, vector, settings, **filters)
        else:
            hits = search(connection, vector, settings, **filters)

    if args.command == 'answer':
        from answer import INSUFFICIENT, generate_answer, load_generator

        if not hits:
            print(INSUFFICIENT)
            return
        generator = config['generation']
        tokenizer, language_model = load_generator(generator)
        response, references = generate_answer(args.question, hits, tokenizer, language_model,
                                               max_new_tokens=generator['max_new_tokens'])
        print(response)
        for index in references:
            print(f"[{index}] {hits[index - 1]['citation_url']}")
        return

    if not hits:
        print('No filing passages matched those filters.')
    for number, hit in enumerate(hits, start=1):
        score = (f"fusion score {hit['rrf_score']:.3f}" if args.mode == 'hybrid'
                 else f"cosine similarity {hit['similarity']:.3f}")
        print(f"\n[{number}] {hit['chunk_id']} ({score})")
        print(hit['text'])
        print(hit['citation_url'])


if __name__ == '__main__':
    main()
