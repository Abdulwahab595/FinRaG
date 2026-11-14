"""Create retrieval chunks with filing citations and table context."""

import json
import re
from collections import deque
from itertools import groupby
from pathlib import Path
from typing import NamedTuple


TEXT_WORDS = 140
CONTEXT_WORDS = 60
YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
NUMBER = re.compile(r'\(?[+-]?\d[\d,.]*\)?%?')
METADATA = ('document_id', 'company', 'ticker', 'fiscal_year', 'fiscal_year_end',
            'form', 'source_url', 'citation_url', 'anchor')


class Cell(NamedTuple):
    start: int
    end: int
    text: str


def table_grid(rows):
    """Find the visible column positions of cells, accounting for spans."""
    spanning = []
    for row_number, row in enumerate(rows, start=1):
        spanning = [(last, cell) for last, cell in spanning if last >= row_number]
        carried = [cell for _, cell in spanning]
        cells = list(carried)
        column = 0
        for raw_cell in row:
            while any(cell.start <= column < cell.end for cell in carried):
                column += 1
            end = column + max(1, raw_cell.get('colspan', 1))
            cell = Cell(column, end, raw_cell['text'])
            cells.append(cell)
            rowspan = raw_cell.get('rowspan', 1)
            if rowspan != 1:
                last = row_number + rowspan - 1 if rowspan else len(rows)
                spanning.append((last, cell))
            column = end
        visible = sorted(cell for cell in cells if cell.text)
        if visible:
            yield row_number, visible


def column_headers(rows):
    """Recognize a leading row of period labels or descriptive column headers."""
    fallback = (None, [])
    for row_number, cells in rows[:5]:
        columns = [cell for cell in cells if cell.start > 0]
        if any(NUMBER.fullmatch(cell.text) and not YEAR.fullmatch(cell.text) for cell in columns):
            break
        if len({year for cell in columns for year in YEAR.findall(cell.text)}) >= 2:
            return row_number, columns
        if len(columns) >= 2 and fallback[0] is None:
            fallback = row_number, columns
    return fallback


def table_row_text(cells, headers):
    groups = {header: [] for header in headers}
    fields = []
    for cell in cells:
        matching = next((header for header in headers
                         if header.start <= cell.start and cell.end <= header.end), None)
        if matching is None:
            fields.append((cell.start, cell.text))
        else:
            groups[matching].append(cell.text)
    fields.extend((header.start, f"{header.text}: {' '.join(values)}")
                  for header, values in groups.items() if values)
    return ' | '.join(text for _, text in sorted(fields))


def table_chunks(block, context):
    rows = list(table_grid(block['rows']))
    # Keep at least the last visible row as content, even for a header-only table.
    header_number, headers = column_headers(rows[:-1])
    lead = [' '.join(item['text'].split()[-CONTEXT_WORDS:]) for item in context]
    if header_number is not None:
        lead.extend(' | '.join(cell.text for cell in cells)
                    for number, cells in rows if number <= header_number)

    section = ''
    block_ids = [item['block_id'] for item in context] + [block['block_id']]
    for number, cells in rows:
        if header_number is not None and number <= header_number:
            continue
        is_section = len(cells) == 1 and cells[0].start == 0 and cells[0].text.endswith(':')
        if is_section and number != rows[-1][0]:
            section = cells[0].text
            continue
        row_text = table_row_text(cells, headers)
        text = '\n'.join(filter(None, [*lead, section, row_text]))
        yield make_chunk(block, f'r{number:03d}', text, block_ids, row_number=number)


def text_chunks(blocks):
    parts = []
    count = 0
    number = 0
    first = None
    for block in blocks:
        words = block['text'].split()
        for start in range(0, len(words), TEXT_WORDS):
            piece = words[start:start + TEXT_WORDS]
            if count + len(piece) > TEXT_WORDS:
                number += 1
                yield make_chunk(first, f't{number:03d}', '\n\n'.join(text for _, text in parts),
                                 list(dict.fromkeys(block_id for block_id, _ in parts)))
                count, parts = 0, []
            if not parts:
                first = block
            parts.append((block['block_id'], ' '.join(piece)))
            count += len(piece)
    if parts:
        yield make_chunk(first, f't{number + 1:03d}', '\n\n'.join(text for _, text in parts),
                         list(dict.fromkeys(block_id for block_id, _ in parts)))


def make_chunk(block, suffix, text, block_ids, **extra):
    return {
        'chunk_id': f"{block['block_id']}-{suffix}",
        **{key: block[key] for key in METADATA},
        'kind': block['kind'],
        'block_ids': block_ids,
        'text': text,
        **extra,
    }


def filing_chunks(blocks):
    context = deque(maxlen=2)
    for kind, group in groupby(blocks, key=lambda block: block['kind']):
        if kind == 'text':
            for _, section in groupby(group, key=lambda block: block['citation_url']):
                section = list(section)
                yield from text_chunks(section)
                context.extend(section[-2:])
        else:
            for block in group:
                yield from table_chunks(block, context)
                context.clear()


def main():
    directory = Path('data/processed')
    output = directory / 'filing_chunks.jsonl'
    temporary = output.with_suffix('.tmp')
    count = 0
    try:
        with (directory / 'filing_blocks.jsonl').open(encoding='utf-8') as source, \
                temporary.open('w', encoding='utf-8', newline='\n') as stream:
            blocks = (json.loads(line) for line in source)
            for _, filing in groupby(blocks, key=lambda block: block['document_id']):
                for chunk in filing_chunks(filing):
                    stream.write(json.dumps(chunk, ensure_ascii=False) + '\n')
                    count += 1
        if not count:
            raise ValueError('No retrieval chunks were created')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Wrote {count} retrieval chunks to {output}')


if __name__ == '__main__':
    main()
