"""Comprehensive automated CI test suite checking code, config, RAG logic, pgvector DB, Docker configs, and FastAPI."""

from decimal import Decimal
import json
import os
import py_compile
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Response
import psycopg
from psycopg.rows import dict_row
import yaml

import answer
import app as finrag_app
import comparison
from comparison import Revenue
import retrieval


REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_SCRIPTS = (
    'agents.py',
    'answer.py',
    'app.py',
    'chunk.py',
    'comparison.py',
    'embed.py',
    'evaluate.py',
    'prepare_training.py',
    'preprocess.py',
    'retrieval.py',
    'train.py',
)

SAMPLE_HITS = [
    {
        'chunk_id': 'msft-2024-10k-r12',
        'ticker': 'MSFT',
        'fiscal_year': 2024,
        'text': (
            'INCOME STATEMENTS\n'
            '(In millions, except per share amounts)\n'
            'Total revenue | June 30, 2024: $245,122 | June 30, 2023: $211,915'
        ),
        'citation_url': 'https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm#income',
        'similarity': 0.8921,
        'rrf_score': 0.0952,
    }
]


class ProjectIntegrityTests(unittest.TestCase):
    """Check that no project script, configuration, Docker exclusion, or DVC pipeline file is broken."""

    def test_all_python_scripts_compile_cleanly(self):
        for script_name in PROJECT_SCRIPTS:
            script_path = REPO_ROOT / script_name
            self.assertTrue(script_path.is_file(), f'Missing script: {script_name}')
            py_compile.compile(str(script_path), doraise=True)

    def test_params_yaml_and_dvc_pipeline_valid(self):
        params = yaml.safe_load((REPO_ROOT / 'params.yaml').read_text(encoding='utf-8'))
        self.assertIn('embedding', params)
        self.assertIn('generation', params)
        self.assertIn('training', params)
        self.assertEqual(params['embedding']['max_seq_length'], 320)

        dvc_yaml = yaml.safe_load((REPO_ROOT / 'dvc.yaml').read_text(encoding='utf-8'))
        dvc_lock = yaml.safe_load((REPO_ROOT / 'dvc.lock').read_text(encoding='utf-8'))
        expected_stages = {'preprocess', 'chunk', 'embed', 'prepare_training'}
        self.assertEqual(set(dvc_yaml['stages'].keys()), expected_stages)
        self.assertEqual(set(dvc_lock['stages'].keys()), expected_stages)

    def test_evaluation_questions_and_filings_manifest(self):
        questions_path = REPO_ROOT / 'evaluation' / 'questions.jsonl'
        cases = [json.loads(line) for line in questions_path.read_text(encoding='utf-8').splitlines() if line]
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({c['id'] for c in cases}), 12)

        filings_lines = (REPO_ROOT / 'filings.csv').read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(filings_lines), 5)

    def test_dockerignore_excludes_local_credentials_and_compose_has_service_healthchecks(self):
        dockerignore_lines = {
            line.strip()
            for line in (REPO_ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.strip().startswith('#')
        }
        self.assertIn('.dvc/config.local', dockerignore_lines)
        self.assertIn('.env', dockerignore_lines)

        compose = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
        services = compose['services']
        self.assertIn('healthcheck', services['db'])
        self.assertIn('healthcheck', services['api'])
        self.assertIn('healthcheck', services['mlflow'])
        mlflow_test = ' '.join(services['mlflow']['healthcheck']['test'])
        api_test = ' '.join(services['api']['healthcheck']['test'])
        self.assertIn('5000/health', mlflow_test)
        self.assertIn('8000/health', api_test)


class CoreLogicTests(unittest.TestCase):
    """Check citation verification, hallucination blocking, revenue extraction, and RRF fusion."""

    def test_citation_checker_accepts_grounded_numbers_and_rejects_hallucinations(self):
        passages = ['MSFT FY2024\nTotal revenue was $245,122 million in fiscal 2024.']
        valid_text, refs = answer.check_answer(
            "Microsoft's total revenue was $245,122 million in 2024. [1]", passages
        )
        self.assertEqual(refs, [1])
        self.assertIn('245,122', valid_text)

        rejected_text, rejected_refs = answer.check_answer(
            "Microsoft's total revenue was $999,999 million in 2024. [1]", passages
        )
        self.assertEqual(rejected_text, answer.INSUFFICIENT)
        self.assertEqual(rejected_refs, [])

    def test_income_statement_revenue_extraction_and_growth_math(self):
        rows = [
            {
                'ticker': 'AAPL',
                'fiscal_year': 2023,
                'text': 'CONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)\nTotal net sales | September 30, 2023: $383,285',
                'citation_url': 'https://sec.gov/aapl-2023',
            },
            {
                'ticker': 'AAPL',
                'fiscal_year': 2024,
                'text': 'CONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)\nTotal net sales | September 28, 2024: $391,035',
                'citation_url': 'https://sec.gov/aapl-2024',
            },
            {
                'ticker': 'MSFT',
                'fiscal_year': 2023,
                'text': 'INCOME STATEMENTS\n(In millions)\nTotal revenue | June 30, 2023: $211,915',
                'citation_url': 'https://sec.gov/msft-2023',
            },
            {
                'ticker': 'MSFT',
                'fiscal_year': 2024,
                'text': 'INCOME STATEMENTS\n(In millions)\nTotal revenue | June 30, 2024: $245,122',
                'citation_url': 'https://sec.gov/msft-2024',
            },
        ]
        verified = comparison.verify_revenue(rows)
        results = comparison.calculate_growth(verified, ['AAPL', 'MSFT'], 2023, 2024)
        self.assertAlmostEqual(float(results[0][3]), 2.02199, places=4)
        self.assertAlmostEqual(float(results[1][3]), 15.66996, places=4)

    def test_reciprocal_rank_fusion_orders_consensus_hit_first(self):
        semantic = [{'chunk_id': 'c1', 'text': 'a'}, {'chunk_id': 'c2', 'text': 'b'}]
        keyword = [{'chunk_id': 'c2', 'text': 'b'}, {'chunk_id': 'c3', 'text': 'c'}]
        fused = retrieval.fuse_rankings((semantic, keyword), limit=2)
        self.assertEqual(fused[0]['chunk_id'], 'c2')


class FinRaGFastAPITests(unittest.TestCase):
    """Check FastAPI routes, Web UI, strict /health readiness (200 vs 503), DVC restore, search, RAG, and compare."""

    def test_openapi_schema_registers_all_endpoints(self):
        schema = finrag_app.app.openapi()
        self.assertEqual(schema['info']['title'], 'FinRaG Inference Server')
        expected_paths = {'/health', '/index', '/search', '/answer', '/compare', '/agent/compare'}
        self.assertTrue(expected_paths.issubset(set(schema['paths'].keys())))

    def test_root_serves_web_ui(self):
        response = finrag_app.serve_ui()
        self.assertEqual(response.status_code, 200)
        body = response.body.decode('utf-8')
        self.assertIn('FinRaG Inference Server', body)
        self.assertIn('/agent/compare', body)
        self.assertIn(r"\n\n---\n\n", body)

    @patch('app.get_indexed_chunk_count', return_value=(True, 4096))
    @patch('app.data_files_exist', return_value=True)
    def test_health_endpoint_returns_200_when_ready(self, _mock_files, _mock_db):
        resp = Response()
        body = finrag_app.health_check(resp)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body.status, 'ok')
        self.assertTrue(body.database_connected)
        self.assertEqual(body.indexed_chunks, 4096)

    def test_health_endpoint_returns_503_when_db_disconnected_or_unindexed_or_missing_files(self):
        cases = (
            ((False, 0), True),    # DB disconnected
            ((True, 0), True),     # DB connected but 0 indexed chunks
            ((True, 4096), False), # DVC data files missing
        )
        for (connected, count), files_present in cases:
            with patch('app.get_indexed_chunk_count', return_value=(connected, count)), \
                 patch('app.data_files_exist', return_value=files_present):
                resp = Response()
                body = finrag_app.health_check(resp)
                self.assertEqual(resp.status_code, 503)
                self.assertEqual(body.status, 'degraded')

    @patch('app.subprocess.run')
    def test_restore_dvc_data_invokes_dvc_pull_with_dagshub_token(self, mock_run):
        state = {'exists': False}

        def fake_exists():
            return state['exists']

        def fake_subproc(cmd, **kwargs):
            if 'pull' in cmd:
                self.assertEqual(kwargs['env']['AWS_ACCESS_KEY_ID'], 'test-token-40')
                self.assertEqual(kwargs['env']['AWS_SECRET_ACCESS_KEY'], 'test-token-40')
                state['exists'] = True

        mock_run.side_effect = fake_subproc
        with patch('app.data_files_exist', side_effect=fake_exists), \
             patch.dict(os.environ, {'DAGSHUB_TOKEN': 'test-token-40'}, clear=False):
            self.assertTrue(finrag_app.restore_dvc_data())

    @patch('app._run_retrieval', return_value=SAMPLE_HITS)
    def test_search_vector_and_hybrid(self, _mock_retrieval):
        for mode, expected_type in (('vector', 'cosine_similarity'), ('hybrid', 'rrf_score')):
            payload = finrag_app.SearchRequest(
                question="What was Microsoft's total revenue in fiscal 2024?",
                ticker='msft',
                year=2024,
                top_k=5,
                mode=mode,
            )
            body = finrag_app.search_passages(payload)
            self.assertEqual(body.ticker, 'MSFT')
            self.assertEqual(body.mode, mode)
            self.assertEqual(len(body.hits), 1)
            self.assertEqual(body.hits[0].chunk_id, 'msft-2024-10k-r12')
            self.assertEqual(body.hits[0].score_type, expected_type)

    @patch('app.get_generator', return_value=(object(), object()))
    @patch(
        'app.generate_answer',
        return_value=("Microsoft's total revenue in fiscal 2024 was $245,122 million. [1]", [1]),
    )
    @patch('app._run_retrieval', return_value=SAMPLE_HITS)
    def test_answer_endpoint_returns_verified_citations(self, _mock_ret, _mock_gen, _mock_load):
        payload = finrag_app.AnswerRequest(
            question="What was Microsoft's total revenue in fiscal 2024?",
            ticker='MSFT',
            year=2024,
            top_k=1,
            mode='vector',
        )
        body = finrag_app.answer_question(payload)
        self.assertTrue(body.sufficient)
        self.assertIn('245,122', body.answer)
        self.assertEqual(len(body.citations), 1)
        self.assertEqual(body.citations[0].reference_id, 1)
        self.assertEqual(body.citations[0].ticker, 'MSFT')

    @patch('app.psycopg.connect')
    @patch(
        'app.compare_revenue',
        return_value=[
            (
                'AAPL',
                Revenue(Decimal('383285'), 'https://sec.gov/aapl-2023'),
                Revenue(Decimal('391035'), 'https://sec.gov/aapl-2024'),
                Decimal('2.021994077514121345734896996'),
            ),
            (
                'MSFT',
                Revenue(Decimal('211915'), 'https://sec.gov/msft-2023'),
                Revenue(Decimal('245122'), 'https://sec.gov/msft-2024'),
                Decimal('15.66996201307127857867541231'),
            ),
        ],
    )
    def test_compare_endpoint(self, _mock_compare, _mock_connect):
        payload = finrag_app.CompareRequest(tickers=['AAPL', 'MSFT'], from_year=2023, to_year=2024)
        body = finrag_app.compare_companies(payload)
        self.assertEqual(len(body.comparisons), 2)
        self.assertEqual(body.comparisons[0].ticker, 'AAPL')
        self.assertEqual(body.comparisons[0].growth_pct, 2.02)
        self.assertEqual(body.comparisons[1].ticker, 'MSFT')
        self.assertEqual(body.comparisons[1].growth_pct, 15.67)

    def test_compare_validation_rejects_same_ticker(self):
        payload = finrag_app.CompareRequest(tickers=['AAPL', 'AAPL'], from_year=2023, to_year=2024)
        with self.assertRaises(HTTPException) as ctx:
            finrag_app.compare_companies(payload)
        self.assertEqual(ctx.exception.status_code, 422)


class LiveDatabaseSmokeTest(unittest.TestCase):
    """When FINRAG_DATABASE_URL is reachable, verify pgvector extension and SQL queries."""

    def test_pgvector_connection_if_configured(self):
        dsn = os.environ.get('FINRAG_DATABASE_URL')
        if not dsn:
            self.skipTest('FINRAG_DATABASE_URL not set')
        try:
            with psycopg.connect(dsn, connect_timeout=2, row_factory=dict_row) as conn:
                conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
                row = conn.execute("SELECT '[1,2,3]'::vector <=> '[1,2,3]'::vector AS dist").fetchone()
                self.assertAlmostEqual(float(row['dist']), 0.0, places=5)
        except psycopg.OperationalError:
            if os.environ.get('GITHUB_ACTIONS') == 'true':
                self.fail('PostgreSQL pgvector service container is unreachable in CI!')
            self.skipTest('Local PostgreSQL server not reachable from current environment')


if __name__ == '__main__':
    unittest.main()
