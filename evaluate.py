"""Measure and log retrieval quality for the labeled filing passages."""

import hashlib
import json
import os
from pathlib import Path

import mlflow
import psycopg
import torch
import yaml
from psycopg.rows import dict_row

from embed import load_model
from retrieval import HYBRID_CANDIDATES, RRF_OFFSET, hybrid_search, search


QUESTIONS = Path('evaluation/questions.jsonl')
TOP_K = 5
EXPERIMENT = 'FinRaG retrieval'


def evaluate(connection, model, settings, cases):
    expected_ids = [case['expected_chunk_id'] for case in cases]
    rows = connection.execute('''
        SELECT chunk_id, ticker, fiscal_year
        FROM finrag_chunks WHERE chunk_id = ANY(%s)
    ''', (expected_ids,)).fetchall()
    scope_by_id = {row['chunk_id']: (row['ticker'], row['fiscal_year']) for row in rows}
    for case in cases:
        if scope_by_id.get(case['expected_chunk_id']) != (case['ticker'], case['fiscal_year']):
            raise ValueError(f"Missing or mismatched evidence for {case['id']}. Check the dataset and rebuild the index.")

    questions = [case['question'] for case in cases]
    vectors = model.encode(questions, normalize_embeddings=True)
    results = []
    for case, vector in zip(cases, vectors):
        scope = {'limit': TOP_K, 'ticker': case['ticker'], 'year': case['fiscal_year']}
        rankings = {
            'vector': search(connection, vector, settings, **scope),
            'hybrid': hybrid_search(connection, case['question'], vector, settings, **scope),
        }
        expected = case['expected_chunk_id']
        retrieved = {mode: [hit['chunk_id'] for hit in hits] for mode, hits in rankings.items()}
        ranks = {mode: ids.index(expected) + 1 if expected in ids else None for mode, ids in retrieved.items()}
        results.append({'id': case['id'], 'expected_chunk_id': expected, 'ranks': ranks, 'retrieved': retrieved})
    return results


def setup_tracking(experiment_name=EXPERIMENT):
    if not os.environ.get('MLFLOW_TRACKING_URI'):
        local = Path('.mlflow').resolve()
        local.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(local / 'tracking.db').as_posix()}")
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(experiment_name, artifact_location=(local / 'artifacts').as_uri())
    mlflow.set_experiment(experiment_name)


def log_evaluation(results, settings, questions_sha256):
    setup_tracking()
    for mode in ('vector', 'hybrid'):
        report = [
            {
                'id': result['id'],
                'expected_chunk_id': result['expected_chunk_id'],
                'rank': result['ranks'][mode],
                'retrieved_chunk_ids': result['retrieved'][mode],
            }
            for result in results
        ]
        ranks = [row['rank'] for row in report]
        total = len(ranks)
        hits_at_1 = ranks.count(1)
        hits_at_k = total - ranks.count(None)
        params = {
            'retrieval_mode': mode,
            'embedding_model': settings['model_id'],
            'embedding_revision': settings['revision'],
            'max_seq_length': settings['max_seq_length'],
            'top_k': TOP_K,
            'question_count': total,
            'questions_sha256': questions_sha256,
            'filters': 'ticker,fiscal_year',
        }
        if mode == 'hybrid':
            params.update(hybrid_candidates=HYBRID_CANDIDATES, rrf_offset=RRF_OFFSET)

        with mlflow.start_run(run_name=mode) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({'hit_at_1': hits_at_1 / total, f'hit_at_{TOP_K}': hits_at_k / total})
            mlflow.log_dict({'questions': report}, 'retrieval_results.json')

        print(f'\n{mode.title()} Hit@1: {hits_at_1}/{total} ({hits_at_1 / total:.1%})')
        print(f'{mode.title()} Hit@{TOP_K}: {hits_at_k}/{total} ({hits_at_k / total:.1%})')
        print(f'MLflow run: {run.info.run_id}')


def main():
    dsn = os.environ.get('FINRAG_DATABASE_URL')
    if not dsn:
        raise SystemExit('Set FINRAG_DATABASE_URL to your FinRaG PostgreSQL connection URL.')
    questions = QUESTIONS.read_bytes()
    cases = [json.loads(line) for line in questions.decode('utf-8').splitlines()]
    if not cases or len({case['id'] for case in cases}) != len(cases):
        raise SystemExit('Provide at least one evaluation question and a unique ID for each.')
    settings = yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))['embedding']
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(settings)

    with psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row) as connection:
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        connection.execute('SET LOCAL hnsw.iterative_scan = strict_order')
        results = evaluate(connection, model, settings, cases)

    print(f"{'Question':<26} {'Vector rank':>12} {'Hybrid rank':>12}")
    for result in results:
        vector = result['ranks']['vector'] or '-'
        hybrid = result['ranks']['hybrid'] or '-'
        print(f"{result['id']:<26} {vector:>12} {hybrid:>12}")
        if hybrid == '-':
            print(f"  Expected: {result['expected_chunk_id']}")
            print(f"  Retrieved (hybrid): {', '.join(result['retrieved']['hybrid']) or '(none)'}")

    log_evaluation(results, settings, hashlib.sha256(questions).hexdigest())


if __name__ == '__main__':
    main()
