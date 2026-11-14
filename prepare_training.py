"""Build question–passage pairs from financial statement rows."""

import json
from collections import defaultdict
from pathlib import Path


CHUNKS = Path('data/processed/filing_chunks.jsonl')
VALIDATION = Path('evaluation/questions.jsonl')
OUTPUT = Path('data/processed/training_pairs.jsonl')
STATEMENTS = {
    'consolidated statements of operations': 'income',
    'income statements': 'income',
    'consolidated balance sheets': 'balance',
    'balance sheets': 'balance',
    'consolidated statements of cash flows': 'cash_flow',
    'cash flows statements': 'cash_flow',
}

# Each question maps to one line item in a particular statement.
METRICS = {
    'cost_of_revenue': ('income', ('total cost of sales', 'total cost of revenue'),
                        'What was the total cost of revenue for {company} in fiscal {year}?'),
    'gross_margin': ('income', ('gross margin',),
                     'How much gross profit did {company} report for fiscal {year}?'),
    'operating_income': ('income', ('operating income',),
                         'What operating profit did {company} earn in fiscal {year}?'),
    'income_tax_provision': ('income', ('provision for income taxes',),
                             'What income tax provision did {company} report for fiscal {year}?'),
    'cash_and_equivalents': ('balance', ('cash and cash equivalents',),
                             'How much cash and cash equivalents did {company} hold at fiscal year-end {year}?'),
    'inventories': ('balance', ('inventories',),
                    'What was the carrying value of inventories for {company} at fiscal year-end {year}?'),
    'current_assets': ('balance', ('total current assets',),
                       'What were the current assets of {company} at fiscal year-end {year}?'),
    'current_liabilities': ('balance', ('total current liabilities',),
                            'How much did {company} report in current liabilities at fiscal year-end {year}?'),
    'total_liabilities': ('balance', ('total liabilities',),
                          'What were the total liabilities of {company} at fiscal year-end {year}?'),
    'equity': ('balance', ('total shareholders’ equity', 'total stockholders’ equity'),
               'What was total equity attributable to shareholders of {company} at fiscal year-end {year}?'),
    'dividends_paid': ('cash_flow', ('payments for dividends and dividend equivalents', 'common stock cash dividends paid'),
                       'How much cash did {company} pay out as dividends during fiscal {year}?'),
    'financing_cash_used': ('cash_flow', ('cash used in financing activities', 'net cash used in financing'),
                            'How much net cash did {company} use in financing activities during fiscal {year}?'),
}


def load_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def statement_row(chunk):
    context, _, row = chunk['text'].lower().rpartition('\n')
    statement = next((STATEMENTS[line] for line in context.splitlines() if line in STATEMENTS), None)
    return statement, row.split(' | ', 1)[0]


def prepare_pairs(chunks, validation):
    by_id = {chunk['chunk_id']: chunk for chunk in chunks}
    if not by_id or len(by_id) != len(chunks) or not validation:
        raise ValueError('Expected unique filing chunks and labeled validation questions')
    validation_rows = {statement_row(by_id[case['expected_chunk_id']]) for case in validation}
    validation_questions = {case['question'].strip().casefold() for case in validation}

    filings = defaultdict(list)
    for chunk in chunks:
        filings[chunk['document_id']].append(chunk)
    pairs = []
    for document_id, filing in sorted(filings.items()):
        company = filing[0]['company']
        year = filing[0]['fiscal_year']
        rows = defaultdict(list)
        for chunk in filing:
            if chunk['kind'] == 'table':
                rows[statement_row(chunk)].append(chunk['chunk_id'])

        for metric, (statement, labels, template) in METRICS.items():
            keys = [(statement, label) for label in labels]
            matches = [chunk_id for key in keys for chunk_id in rows[key]]
            if len(matches) != 1:
                raise ValueError(f'Expected one {metric} passage in {document_id}, found {len(matches)}')
            question = template.format(company=company, year=year)
            if validation_rows.intersection(keys) or question.casefold() in validation_questions:
                raise ValueError(f'Training pair overlaps validation for {document_id} {metric}')
            pairs.append({'question': question, 'positive_chunk_id': matches[0], 'metric': metric})
    return pairs


def main():
    pairs = prepare_pairs(load_rows(CHUNKS), load_rows(VALIDATION))
    temporary = OUTPUT.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            for pair in pairs:
                stream.write(json.dumps(pair, ensure_ascii=False) + '\n')
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Wrote {len(pairs)} question–passage training pairs')


if __name__ == '__main__':
    main()
