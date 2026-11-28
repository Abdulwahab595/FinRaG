"""Automated unit and integration tests for the FinRaG FastAPI inference server."""

from decimal import Decimal
import unittest
from unittest.mock import patch

from fastapi import HTTPException

import app as finrag_app
from comparison import Revenue


SAMPLE_HITS = [
    {
        'chunk_id': 'msft-2024-10k-r12',
        'ticker': 'MSFT',
        'fiscal_year': 2024,
        'text': 'INCOME STATEMENTS\n(In millions, except per share amounts)\nTotal revenue | June 30, 2024: $245,122 | June 30, 2023: $211,915',
        'citation_url': 'https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm#income',
        'similarity': 0.8921,
        'rrf_score': 0.0952,
    }
]


class FinRaGFastAPITests(unittest.TestCase):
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
    def test_health_endpoint(self, _mock_files, _mock_db):
        body = finrag_app.health_check()
        self.assertEqual(body.status, 'ok')
        self.assertTrue(body.database_connected)
        self.assertEqual(body.indexed_chunks, 4096)
        self.assertEqual(body.embedding_model, 'sentence-transformers/all-MiniLM-L6-v2')
        self.assertEqual(body.generation_model, 'Qwen/Qwen2.5-0.5B-Instruct')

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


if __name__ == '__main__':
    unittest.main()
