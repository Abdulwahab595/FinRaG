"""Compare annual consolidated revenue using cited income statement rows."""

import re
from decimal import Decimal
from typing import NamedTuple

from psycopg.rows import dict_row


STATEMENT_HEADINGS = {'income statements', 'consolidated statements of operations'}
TOTAL_LABELS = {'total revenue', 'total net sales'}
AMOUNT = re.compile(r'\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')


class Revenue(NamedTuple):
    amount: Decimal
    citation_url: str


def statement_revenue(text, year):
    """Read the amount under the requested fiscal year in a supported statement."""
    *context, row = text.strip().casefold().split('\n')
    if not STATEMENT_HEADINGS.intersection(context):
        return None
    if not any(line.startswith('(in millions') for line in context):
        return None

    label, *columns = (field.strip() for field in row.split('|'))
    if label not in TOTAL_LABELS:
        return None
    period = re.compile(rf'(?:[a-z]+ \d{{1,2}}, )?{year}')
    values = []
    for column in columns:
        heading, _, value = column.partition(':')
        if period.fullmatch(heading.strip()) and AMOUNT.fullmatch(value.strip()):
            values.append(Decimal(value.strip().lstrip('$').replace(',', '')))
    if len(values) == 1:
        return values[0]
    return None


def statement_candidates(connection, tickers, years):
    with connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute('''
            SELECT chunk_id, ticker, fiscal_year, text, citation_url
            FROM finrag_chunks
            WHERE ticker = ANY(%s) AND fiscal_year = ANY(%s)
              AND text ILIKE ANY(%s)
            ORDER BY chunk_id
        ''', (list(tickers), list(years),
              ['%\nTotal revenue |%', '%\nTotal net sales |%'])).fetchall()


def verify_revenue(rows):
    figures = {}
    for row in rows:
        ticker, year = row['ticker'], row['fiscal_year']
        amount = statement_revenue(row['text'], year)
        if amount is None or not row['citation_url']:
            continue
        key = (ticker, year)
        if key in figures and figures[key].amount != amount:
            raise ValueError(f'Conflicting consolidated revenue figures for {ticker} FY{year}.')
        figures.setdefault(key, Revenue(amount, row['citation_url']))
    return figures


def compare_revenue(connection, tickers, start_year, end_year):
    """Fetch evidence for both companies and both years in one database query."""
    rows = statement_candidates(connection, tickers, (start_year, end_year))
    return calculate_growth(verify_revenue(rows), tickers, start_year, end_year)


def calculate_growth(figures, tickers, start_year, end_year):
    missing = [f'{ticker} FY{year}' for ticker in tickers for year in (start_year, end_year)
               if (ticker, year) not in figures]
    if missing:
        raise ValueError(f"Missing consolidated revenue evidence for {', '.join(missing)}.")

    comparisons = []
    for ticker in tickers:
        start = figures[ticker, start_year]
        end = figures[ticker, end_year]
        growth = (end.amount - start.amount) * 100 / start.amount if start.amount else None
        comparisons.append((ticker, start, end, growth))
    return comparisons


def print_comparison(comparisons, start_year, end_year):
    print('Consolidated annual revenue (USD millions)')
    print(f"{'Company':<9} {f'FY{start_year}':>16} {f'FY{end_year}':>16} {'Change':>11}")
    citations = []
    for ticker, start, end, growth in comparisons:
        first = len(citations) + 1
        citations.extend(((ticker, start_year, start.citation_url), (ticker, end_year, end.citation_url)))
        prior = f'{start.amount:,} [{first}]'
        latest = f'{end.amount:,} [{first + 1}]'
        change = f'{growth:+.2f}%' if growth is not None else 'n/a'
        print(f'{ticker:<9} {prior:>16} {latest:>16} {change:>11}')
    print()
    for number, (ticker, year, url) in enumerate(citations, start=1):
        print(f'[{number}] {ticker} FY{year} {url}')
