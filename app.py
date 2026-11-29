"""FastAPI inference server and interactive web UI for FinRaG Phase 2."""

from contextlib import asynccontextmanager
import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal, Optional

import psycopg
import torch
import yaml
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from agents import INITIAL_TOP_K, build_workflow, choose_search
from answer import INSUFFICIENT, MODEL_FILES as GEN_MODEL_FILES, generate_answer
from comparison import calculate_growth, compare_revenue, statement_candidates
from embed import load_model
from huggingface_hub import snapshot_download
from retrieval import CHUNKS, EMBEDDINGS, hybrid_search, index_chunks, search
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_DSN = 'postgresql://finrag:finrag@127.0.0.1:55432/finrag'
PARAMS_PATH = Path('params.yaml')

_model_lock = threading.Lock()
_encoder = None
_tokenizer = None
_language_model = None


def get_dsn() -> str:
    return os.environ.get('FINRAG_DATABASE_URL', DEFAULT_DSN)


def load_config() -> dict:
    return yaml.safe_load(PARAMS_PATH.read_text(encoding='utf-8'))


def get_encoder():
    global _encoder
    if _encoder is None:
        with _model_lock:
            if _encoder is None:
                settings = load_config()['embedding']
                torch.set_num_threads(min(4, torch.get_num_threads()))
                _encoder = load_model(settings)
    return _encoder


def get_generator():
    global _tokenizer, _language_model
    if _tokenizer is None or _language_model is None:
        with _model_lock:
            if _tokenizer is None or _language_model is None:
                settings = load_config()['generation']
                torch.set_num_threads(min(4, torch.get_num_threads()))
                directory = Path('.model-cache') / settings['revision']
                if not all((directory / filename).is_file() for filename in GEN_MODEL_FILES):
                    snapshot_download(
                        settings['model_id'],
                        revision=settings['revision'],
                        allow_patterns=GEN_MODEL_FILES,
                        local_dir=directory,
                    )
                _tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
                _language_model = AutoModelForCausalLM.from_pretrained(
                    directory,
                    local_files_only=True,
                    use_safetensors=True,
                    dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                )
                _language_model.eval()
    return _tokenizer, _language_model


def data_files_exist() -> bool:
    return Path(CHUNKS).is_file() and Path(EMBEDDINGS).is_file()


def restore_dvc_data() -> bool:
    """Pull DVC-tracked data from DagsHub S3 if processed files are missing and credentials exist."""
    if data_files_exist():
        return True
    token = os.environ.get('DAGSHUB_TOKEN')
    access_key = os.environ.get('AWS_ACCESS_KEY_ID') or token
    secret_key = os.environ.get('AWS_SECRET_ACCESS_KEY') or token
    if not access_key or not secret_key:
        return False
    env = os.environ.copy()
    env['AWS_ACCESS_KEY_ID'] = access_key
    env['AWS_SECRET_ACCESS_KEY'] = secret_key
    env.setdefault('DVC_SITE_CACHE_DIR', str(Path('.dvc/tmp/site-cache').resolve()))
    try:
        if not Path('.git').exists():
            subprocess.run(
                [sys.executable, '-m', 'dvc', 'config', '--local', 'core.no_scm', 'true'],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
        subprocess.run(
            [sys.executable, '-m', 'dvc', 'pull'],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as exc:
        print(f'DVC data restore failed: {exc}', flush=True)
        return False
    return data_files_exist()


def get_indexed_chunk_count(dsn: str) -> tuple[bool, int]:
    try:
        with psycopg.connect(dsn, connect_timeout=3) as connection:
            exists = connection.execute(
                "SELECT to_regclass('public.finrag_chunks') IS NOT NULL"
            ).fetchone()[0]
            if not exists:
                return True, 0
            count = connection.execute('SELECT COUNT(*) FROM finrag_chunks').fetchone()[0]
            return True, int(count)
    except Exception:
        return False, 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    dsn = get_dsn()
    if os.environ.get('FINRAG_AUTO_INDEX', '0') == '1':
        if not data_files_exist():
            restore_dvc_data()
        if data_files_exist():
            connected, count = get_indexed_chunk_count(dsn)
            if connected and count == 0:
                try:
                    settings = load_config()['embedding']
                    with psycopg.connect(dsn, connect_timeout=5) as connection:
                        index_chunks(connection, settings)
                except Exception as exc:
                    print(f'Auto-index skipped on startup: {exc}', flush=True)
    if os.environ.get('FINRAG_PRELOAD_MODELS', '0') == '1':
        get_encoder()
        get_generator()
    yield


app = FastAPI(
    title='FinRaG Inference Server',
    description=(
        'Production FastAPI inference server for SEC Form 10-K Retrieval-Augmented Generation, '
        'hybrid pgvector search, and LangGraph agentic financial verification.'
    ),
    version='2.0.0',
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: Literal['ok', 'degraded']
    database_connected: bool
    indexed_chunks: int
    data_files_present: bool
    embedding_model: str
    generation_model: str
    models_loaded: bool


class IndexResponse(BaseModel):
    status: str
    indexed_chunks: int


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What was Microsoft's total revenue in fiscal 2024?"])
    ticker: Optional[str] = Field(default=None, examples=['MSFT'])
    year: Optional[int] = Field(default=None, examples=[2024])
    top_k: int = Field(default=5, ge=1, le=100)
    mode: Literal['vector', 'hybrid'] = Field(default='vector')


class PassageHit(BaseModel):
    rank: int
    chunk_id: str
    ticker: str
    fiscal_year: int
    text: str
    citation_url: str
    score: float
    score_type: Literal['cosine_similarity', 'rrf_score']


class SearchResponse(BaseModel):
    question: str
    mode: Literal['vector', 'hybrid']
    ticker: Optional[str]
    year: Optional[int]
    hits: list[PassageHit]


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What was Microsoft's total revenue in fiscal 2024?"])
    ticker: Optional[str] = Field(default=None, examples=['MSFT'])
    year: Optional[int] = Field(default=None, examples=[2024])
    top_k: int = Field(default=1, ge=1, le=10)
    mode: Literal['vector', 'hybrid'] = Field(default='vector')


class CitationItem(BaseModel):
    reference_id: int
    chunk_id: str
    ticker: str
    fiscal_year: int
    citation_url: str


class AnswerResponse(BaseModel):
    question: str
    mode: Literal['vector', 'hybrid']
    answer: str
    sufficient: bool
    citations: list[CitationItem]
    hits: list[PassageHit]


class CompareRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: ['AAPL', 'MSFT'], min_length=2, max_length=2)
    from_year: int = Field(default=2023, examples=[2023])
    to_year: int = Field(default=2024, examples=[2024])


class CompanyRevenueComparison(BaseModel):
    ticker: str
    from_year: int
    from_revenue_millions: float
    from_citation_url: str
    to_year: int
    to_revenue_millions: float
    to_citation_url: str
    growth_pct: Optional[float]


class CompareResponse(BaseModel):
    unit: str = 'USD millions'
    from_year: int
    to_year: int
    comparisons: list[CompanyRevenueComparison]


class AgentCompareResponse(CompareResponse):
    passes: int
    trace: list[str]


def _format_hits(raw_hits: list[dict], mode: Literal['vector', 'hybrid']) -> list[PassageHit]:
    formatted = []
    for idx, hit in enumerate(raw_hits, start=1):
        score_type = 'rrf_score' if mode == 'hybrid' else 'cosine_similarity'
        score_val = float(hit['rrf_score'] if mode == 'hybrid' else hit['similarity'])
        formatted.append(
            PassageHit(
                rank=idx,
                chunk_id=hit['chunk_id'],
                ticker=hit['ticker'],
                fiscal_year=int(hit['fiscal_year']),
                text=hit['text'],
                citation_url=hit['citation_url'],
                score=round(score_val, 4),
                score_type=score_type,
            )
        )
    return formatted


def _run_retrieval(question: str, ticker: Optional[str], year: Optional[int], top_k: int, mode: str) -> list[dict]:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail='Question must not be empty.')
    config = load_config()
    settings = config['embedding']
    encoder = get_encoder()
    if len(encoder.tokenizer(question, truncation=False)['input_ids']) > encoder.max_seq_length:
        raise HTTPException(
            status_code=422,
            detail=f'The question exceeds the {encoder.max_seq_length}-token limit.',
        )
    vector = encoder.encode(question, normalize_embeddings=True)
    norm_ticker = ticker.strip().upper() if ticker and ticker.strip() else None
    try:
        with psycopg.connect(get_dsn(), connect_timeout=5, row_factory=dict_row) as connection:
            connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            connection.execute('SET LOCAL hnsw.iterative_scan = strict_order')
            filters = {'limit': top_k, 'ticker': norm_ticker, 'year': year}
            if mode == 'hybrid':
                return hybrid_search(connection, question, vector, settings, **filters)
            return search(connection, vector, settings, **filters)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail=f'Database error: {error}') from error


def _format_comparisons(raw_comparisons, from_year: int, to_year: int) -> list[CompanyRevenueComparison]:
    items = []
    for ticker, start, end, growth in raw_comparisons:
        items.append(
            CompanyRevenueComparison(
                ticker=ticker,
                from_year=from_year,
                from_revenue_millions=float(start.amount),
                from_citation_url=start.citation_url,
                to_year=to_year,
                to_revenue_millions=float(end.amount),
                to_citation_url=end.citation_url,
                growth_pct=round(float(growth), 2) if growth is not None else None,
            )
        )
    return items


@app.get('/health', response_model=HealthResponse, tags=['System'])
def health_check(response: Response):
    config = load_config()
    connected, count = get_indexed_chunk_count(get_dsn())
    files_present = data_files_exist()
    ready = connected and files_present and count > 0
    status = 'ok' if ready else 'degraded'
    response.status_code = 200 if ready else 503
    return HealthResponse(
        status=status,
        database_connected=connected,
        indexed_chunks=count,
        data_files_present=files_present,
        embedding_model=config['embedding']['model_id'],
        generation_model=config['generation']['model_id'],
        models_loaded=(_encoder is not None and _language_model is not None),
    )


@app.post('/index', response_model=IndexResponse, tags=['System'])
def rebuild_index():
    if not data_files_exist():
        restore_dvc_data()
    if not data_files_exist():
        raise HTTPException(
            status_code=400,
            detail='DVC processed files not found in data/processed/. Run dvc pull or set DAGSHUB_TOKEN.',
        )
    settings = load_config()['embedding']
    try:
        with psycopg.connect(get_dsn(), connect_timeout=5) as connection:
            count = index_chunks(connection, settings)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail=f'Database error: {error}') from error
    return IndexResponse(status='indexed', indexed_chunks=count)


@app.post('/search', response_model=SearchResponse, tags=['Inference'])
def search_passages(payload: SearchRequest):
    norm_ticker = payload.ticker.strip().upper() if payload.ticker and payload.ticker.strip() else None
    raw_hits = _run_retrieval(payload.question, norm_ticker, payload.year, payload.top_k, payload.mode)
    return SearchResponse(
        question=payload.question.strip(),
        mode=payload.mode,
        ticker=norm_ticker,
        year=payload.year,
        hits=_format_hits(raw_hits, payload.mode),
    )


@app.post('/answer', response_model=AnswerResponse, tags=['Inference'])
def answer_question(payload: AnswerRequest):
    norm_ticker = payload.ticker.strip().upper() if payload.ticker and payload.ticker.strip() else None
    raw_hits = _run_retrieval(payload.question, norm_ticker, payload.year, payload.top_k, payload.mode)
    formatted_hits = _format_hits(raw_hits, payload.mode)
    if not raw_hits:
        return AnswerResponse(
            question=payload.question.strip(),
            mode=payload.mode,
            answer=INSUFFICIENT,
            sufficient=False,
            citations=[],
            hits=[],
        )
    config = load_config()
    tokenizer, language_model = get_generator()
    response_text, references = generate_answer(
        payload.question.strip(),
        raw_hits,
        tokenizer,
        language_model,
        max_new_tokens=config['generation']['max_new_tokens'],
    )
    citations = [
        CitationItem(
            reference_id=ref_idx,
            chunk_id=raw_hits[ref_idx - 1]['chunk_id'],
            ticker=raw_hits[ref_idx - 1]['ticker'],
            fiscal_year=int(raw_hits[ref_idx - 1]['fiscal_year']),
            citation_url=raw_hits[ref_idx - 1]['citation_url'],
        )
        for ref_idx in references
    ]
    return AnswerResponse(
        question=payload.question.strip(),
        mode=payload.mode,
        answer=response_text,
        sufficient=(response_text != INSUFFICIENT and len(citations) > 0),
        citations=citations,
        hits=formatted_hits,
    )


@app.post('/compare', response_model=CompareResponse, tags=['Inference'])
def compare_companies(payload: CompareRequest):
    tickers = [t.strip().upper() for t in payload.tickers if t.strip()]
    if len(tickers) != 2 or tickers[0] == tickers[1] or payload.from_year >= payload.to_year:
        raise HTTPException(
            status_code=422,
            detail='Provide two different tickers and an earlier from_year than to_year.',
        )
    try:
        with psycopg.connect(get_dsn(), connect_timeout=5) as connection:
            raw_comparisons = compare_revenue(connection, tickers, payload.from_year, payload.to_year)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail=f'Database error: {error}') from error

    return CompareResponse(
        from_year=payload.from_year,
        to_year=payload.to_year,
        comparisons=_format_comparisons(raw_comparisons, payload.from_year, payload.to_year),
    )


@app.post('/agent/compare', response_model=AgentCompareResponse, tags=['Agentic Workflow'])
def agent_compare_companies(payload: CompareRequest):
    tickers = [t.strip().upper() for t in payload.tickers if t.strip()]
    if len(tickers) != 2 or tickers[0] == tickers[1] or payload.from_year >= payload.to_year:
        raise HTTPException(
            status_code=422,
            detail='Provide two different tickers and an earlier from_year than to_year.',
        )
    config = load_config()
    settings = config['embedding']
    encoder = get_encoder()
    tokenizer, language_model = get_generator()
    question = (
        f"Compare consolidated annual revenue for {' and '.join(tickers)} "
        f'from fiscal {payload.from_year} to fiscal {payload.to_year}.'
    )
    pending = [(ticker, year) for ticker in tickers for year in (payload.from_year, payload.to_year)]
    trace_lines: list[str] = []

    try:
        with psycopg.connect(get_dsn(), connect_timeout=5, row_factory=dict_row) as connection:
            connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            connection.execute('SET LOCAL hnsw.iterative_scan = strict_order')

            def search_scopes(query_text, scopes):
                mode = choose_search(query_text, tokenizer, language_model)
                queries = [
                    f'What was the total annual revenue for {ticker} in fiscal {year}?'
                    for ticker, year in scopes
                ]
                vectors = encoder.encode(queries, normalize_embeddings=True)
                hits = []
                for (ticker, year), sub_query, vector in zip(scopes, queries, vectors):
                    filters = {'limit': INITIAL_TOP_K, 'ticker': ticker, 'year': year}
                    if mode == 'hybrid':
                        hits.extend(hybrid_search(connection, sub_query, vector, settings, **filters))
                    else:
                        hits.extend(search(connection, vector, settings, **filters))
                trace_lines.append(f'Researcher pass 1: {mode} search retrieved {len(hits)} passages')
                return mode, hits

            def search_statements(scopes):
                rows = [
                    row
                    for ticker, year in scopes
                    for row in statement_candidates(connection, [ticker], [year])
                ]
                trace_lines.append(
                    f'Researcher pass 2: consolidated statement search retrieved {len(rows)} passages'
                )
                return rows

            workflow = build_workflow(search_scopes, search_statements)
            result = workflow.invoke(
                {'question': question, 'pending': pending, 'hits': [], 'verified': {}, 'passes': 0}
            )
            if result['pending']:
                missing = ', '.join(f'{t} FY{y}' for t, y in result['pending'])
                trace_lines.append(f'Verifier missing: {missing}')
            else:
                trace_lines.append('Verifier accepted all four cited values.')

        raw_comparisons = calculate_growth(result['verified'], tickers, payload.from_year, payload.to_year)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail=f'Database error: {error}') from error

    return AgentCompareResponse(
        from_year=payload.from_year,
        to_year=payload.to_year,
        comparisons=_format_comparisons(raw_comparisons, payload.from_year, payload.to_year),
        passes=int(result['passes']),
        trace=trace_lines,
    )


WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FinRaG Inference Server</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px 16px 48px;
      font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
      font-size: 14px;
      background: #f5f5f5;
      color: #222;
      line-height: 1.45;
    }
    .container {
      max-width: 880px;
      margin: 0 auto;
    }
    header {
      background: #fff;
      border: 1px solid #ccc;
      padding: 14px 18px;
      margin-bottom: 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }
    .brand h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 600;
      color: #111;
    }
    .brand p {
      margin: 2px 0 0;
      font-size: 12px;
      color: #555;
    }
    .status-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 12px;
    }
    .badge {
      padding: 4px 8px;
      border: 1px solid #bbb;
      background: #fafafa;
      color: #333;
      text-decoration: none;
    }
    .badge.ok {
      border-color: #2e7d32;
      background: #edf7ed;
      color: #1b5e20;
    }
    .badge.warn {
      border-color: #c62828;
      background: #fdecea;
      color: #b71c1c;
    }
    .card {
      background: #fff;
      border: 1px solid #ccc;
      padding: 16px 18px;
      margin-bottom: 16px;
    }
    .card h2 {
      margin: 0 0 12px;
      padding-bottom: 6px;
      border-bottom: 1px solid #e0e0e0;
      font-size: 15px;
      font-weight: 600;
      color: #111;
    }
    label {
      display: block;
      font-size: 12px;
      font-weight: 600;
      color: #333;
      margin-bottom: 4px;
    }
    input, select, textarea {
      width: 100%;
      padding: 6px 8px;
      border: 1px solid #aaa;
      background: #fff;
      color: #111;
      font-family: inherit;
      font-size: 13px;
      margin-bottom: 12px;
    }
    input:focus, select:focus, textarea:focus {
      outline: none;
      border-color: #333;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 12px;
    }
    @media (max-width: 640px) {
      .grid-3 { grid-template-columns: 1fr; }
    }
    .btn-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 2px;
    }
    button {
      cursor: pointer;
      padding: 6px 12px;
      border: 1px solid #222;
      background: #222;
      color: #fff;
      font-family: inherit;
      font-size: 13px;
    }
    button:hover {
      background: #444;
    }
    button.secondary {
      background: #f0f0f0;
      color: #222;
      border: 1px solid #999;
    }
    button.secondary:hover {
      background: #e2e2e2;
    }
    .output {
      margin-top: 12px;
      padding: 10px 12px;
      background: #fafafa;
      border: 1px solid #ccc;
      font-family: Consolas, "Courier New", monospace;
      font-size: 12.5px;
      white-space: pre-wrap;
      overflow-x: auto;
      color: #111;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 6px;
      font-family: "Segoe UI", Tahoma, sans-serif;
      font-size: 13px;
    }
    th, td {
      border: 1px solid #ccc;
      padding: 6px 8px;
      text-align: left;
    }
    th {
      background: #eee;
      font-weight: 600;
    }
    a {
      color: #0056b3;
      text-decoration: underline;
    }
    a:hover {
      color: #003d82;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>FinRaG Inference Server</h1>
        <p>Form 10-K Retrieval &amp; Revenue Comparison (Apple &amp; Microsoft, FY2023–FY2024)</p>
      </div>
      <div class="status-bar">
        <span id="healthBadge" class="badge">Checking status...</span>
        <button type="button" id="btnIndex" class="secondary">Rebuild Index</button>
        <a href="/docs" class="badge" target="_blank">API Docs (/docs)</a>
      </div>
    </header>

    <section class="card">
      <h2>1. Question Answering &amp; Passage Search</h2>
      <label for="question">Question</label>
      <textarea id="question" rows="2">What was Microsoft's total revenue in fiscal 2024?</textarea>
      <div class="grid-3">
        <div>
          <label for="ticker">Company (Ticker)</label>
          <select id="ticker">
            <option value="MSFT" selected>MSFT</option>
            <option value="AAPL">AAPL</option>
            <option value="">All</option>
          </select>
        </div>
        <div>
          <label for="year">Fiscal Year</label>
          <select id="year">
            <option value="2024" selected>2024</option>
            <option value="2023">2023</option>
            <option value="">All</option>
          </select>
        </div>
        <div>
          <label for="mode">Search Mode</label>
          <select id="mode">
            <option value="vector" selected>vector</option>
            <option value="hybrid">hybrid</option>
          </select>
        </div>
      </div>
      <div class="btn-row">
        <button type="button" id="btnAnswer">Answer (/answer)</button>
        <button type="button" id="btnSearch" class="secondary">Search Passages (/search)</button>
      </div>
      <div id="ragOutput" class="output">Output will appear here.</div>
    </section>

    <section class="card">
      <h2>2. Annual Revenue Comparison</h2>
      <div class="grid-3">
        <div>
          <label for="tickers">Tickers (comma-separated)</label>
          <input id="tickers" value="AAPL, MSFT" />
        </div>
        <div>
          <label for="fromYear">From Year</label>
          <input id="fromYear" type="number" value="2023" />
        </div>
        <div>
          <label for="toYear">To Year</label>
          <input id="toYear" type="number" value="2024" />
        </div>
      </div>
      <div class="btn-row">
        <button type="button" id="btnDirectCompare">Compare Revenue (/compare)</button>
        <button type="button" id="btnAgentCompare" class="secondary">Run Agent Workflow (/agent/compare)</button>
      </div>
      <div id="compareOutput" class="output">Output will appear here.</div>
    </section>
  </div>

  <script>
    async function refreshHealth() {
      const badge = document.getElementById('healthBadge');
      try {
        const res = await fetch('/health');
        const data = await res.json();
        badge.className = 'badge ' + (data.database_connected && data.indexed_chunks > 0 ? 'ok' : 'warn');
        badge.textContent = `DB: ${data.database_connected ? 'Connected' : 'Offline'} | Chunks: ${data.indexed_chunks}`;
      } catch (e) {
        badge.className = 'badge warn';
        badge.textContent = 'Server unreachable';
      }
    }

    async function triggerIndex() {
      const badge = document.getElementById('healthBadge');
      const box = document.getElementById('ragOutput');
      badge.textContent = 'Indexing...';
      box.textContent = 'Indexing 4,096 chunks into PostgreSQL...';
      try {
        const res = await fetch('/index', { method: 'POST' });
        const data = await res.json();
        await refreshHealth();
        if (res.ok) {
          box.textContent = `Indexed ${data.indexed_chunks} filing chunks in PostgreSQL.`;
        } else {
          box.textContent = `Error: ${data.detail || JSON.stringify(data)}`;
        }
      } catch (err) {
        box.textContent = `Network Error: ${err.message}`;
      }
    }

    function getQueryPayload(topK) {
      const ticker = document.getElementById('ticker').value;
      const year = document.getElementById('year').value;
      return {
        question: document.getElementById('question').value,
        ticker: ticker || null,
        year: year ? parseInt(year, 10) : null,
        top_k: topK,
        mode: document.getElementById('mode').value
      };
    }

    async function runAnswer() {
      const box = document.getElementById('ragOutput');
      box.textContent = 'Running retrieval and answer generation...';
      try {
        const res = await fetch('/answer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(getQueryPayload(1))
        });
        const data = await res.json();
        if (!res.ok) {
          box.textContent = 'Error: ' + (data.detail || JSON.stringify(data));
          return;
        }
        let html = `<strong>Answer:</strong> ${data.answer}\n\n`;
        if (data.citations && data.citations.length) {
          html += `<strong>Citations:</strong>\n`;
          for (const c of data.citations) {
            html += `[${c.reference_id}] ${c.ticker} FY${c.fiscal_year}: <a href="${c.citation_url}" target="_blank">${c.citation_url}</a>\n`;
          }
        }
        if (data.hits && data.hits.length) {
          html += `\n<strong>Retrieved Passage (${data.hits[0].chunk_id}, ${data.hits[0].score_type}: ${data.hits[0].score}):</strong>\n${data.hits[0].text}`;
        }
        box.innerHTML = html;
      } catch (err) {
        box.textContent = 'Request failed: ' + err.message;
      }
    }

    async function runSearch() {
      const box = document.getElementById('ragOutput');
      box.textContent = 'Searching passages...';
      try {
        const res = await fetch('/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(getQueryPayload(5))
        });
        const data = await res.json();
        if (!res.ok) {
          box.textContent = 'Error: ' + (data.detail || JSON.stringify(data));
          return;
        }
        if (!data.hits || !data.hits.length) {
          box.textContent = 'No filing passages matched those filters.';
          return;
        }
        box.innerHTML = data.hits.map(h =>
          `<strong>[${h.rank}] ${h.chunk_id}</strong> (${h.score_type}: ${h.score})\n${h.text}\n<a href="${h.citation_url}" target="_blank">${h.citation_url}</a>`
        ).join('\n\n---\n\n');
      } catch (err) {
        box.textContent = 'Request failed: ' + err.message;
      }
    }

    async function runCompare(endpoint) {
      const box = document.getElementById('compareOutput');
      box.textContent = `Running ${endpoint}...`;
      try {
        const tickers = document.getElementById('tickers').value.split(',').map(s => s.trim()).filter(Boolean);
        const from_year = parseInt(document.getElementById('fromYear').value, 10);
        const to_year = parseInt(document.getElementById('toYear').value, 10);
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ tickers, from_year, to_year })
        });
        const data = await res.json();
        if (!res.ok) {
          box.textContent = 'Error: ' + (data.detail || JSON.stringify(data));
          return;
        }
        let html = '';
        if (data.trace) {
          html += `<strong>Agent Workflow (${data.passes} passes):</strong>\n` + data.trace.map(t => '- ' + t).join('\n') + '\n\n';
        }
        html += `<strong>Consolidated Annual Revenue (${data.unit}):</strong>
        <table>
          <thead><tr><th>Company</th><th>FY${data.from_year}</th><th>FY${data.to_year}</th><th>Change</th></tr></thead>
          <tbody>
            ${data.comparisons.map(c => `
              <tr>
                <td><strong>${c.ticker}</strong></td>
                <td>${c.from_revenue_millions.toLocaleString()} (<a href="${c.from_citation_url}" target="_blank">filing</a>)</td>
                <td>${c.to_revenue_millions.toLocaleString()} (<a href="${c.to_citation_url}" target="_blank">filing</a>)</td>
                <td>${c.growth_pct !== null ? (c.growth_pct >= 0 ? '+' : '') + c.growth_pct.toFixed(2) + '%' : 'n/a'}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>`;
        box.innerHTML = html;
      } catch (err) {
        box.textContent = 'Request failed: ' + err.message;
      }
    }

    document.getElementById('btnIndex').addEventListener('click', triggerIndex);
    document.getElementById('btnAnswer').addEventListener('click', runAnswer);
    document.getElementById('btnSearch').addEventListener('click', runSearch);
    document.getElementById('btnAgentCompare').addEventListener('click', () => runCompare('/agent/compare'));
    document.getElementById('btnDirectCompare').addEventListener('click', () => runCompare('/compare'));

    refreshHealth();
  </script>
</body>
</html>
"""


@app.get('/', response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    return HTMLResponse(
        content=WEB_UI_HTML,
        headers={'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0'},
    )
