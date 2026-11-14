"""Convert the versioned SEC HTML filings into ordered text and table blocks."""

import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote


BLOCK_TAGS = {'div', 'p', 'li', 'ul', 'ol', 'section', 'blockquote', 'hr',
              'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
SKIP_TAGS = {'head', 'script', 'style', 'template', 'ix:header', 'ix:hidden'}
VOID_TAGS = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
             'link', 'meta', 'param', 'source', 'track', 'wbr'}
HIDDEN_STYLE = re.compile(r'(?:^|;)(?:display:none|visibility:hidden)(?:!important)?(?:;|$)')


def clean_text(parts):
    return ' '.join(''.join(parts).split())


class FilingParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.anchor = None
        self.parts = []
        self.hidden_tag = None
        self.hidden_depth = 0
        self.table_depth = 0
        self.rows = []
        self.row = None
        self.cell = None

    def add_block(self, kind, **content):
        self.blocks.append({'kind': kind, 'anchor': self.anchor, **content})

    def flush_text(self):
        text = clean_text(self.parts)
        if text:
            self.add_block('text', text=text)
        self.parts.clear()

    def handle_starttag(self, tag, attrs):
        if self.hidden_tag:
            if tag == self.hidden_tag:
                self.hidden_depth += 1
            return

        attrs = dict(attrs)
        style = ''.join((attrs.get('style') or '').lower().split())
        if tag in SKIP_TAGS or 'hidden' in attrs or HIDDEN_STYLE.search(style):
            if tag not in VOID_TAGS:
                self.hidden_tag = tag
                self.hidden_depth = 1
            return

        if not self.table_depth:
            if tag in BLOCK_TAGS or tag == 'table':
                self.flush_text()
            anchor = attrs.get('id') or (attrs.get('name') if tag == 'a' else None)
            if anchor and (tag in BLOCK_TAGS or tag in {'a', 'table'}):
                self.flush_text()
                self.anchor = anchor

        if tag == 'table':
            self.table_depth += 1
        elif self.table_depth == 1 and tag == 'tr':
            self.row = []
        elif self.table_depth == 1 and tag in {'td', 'th'} and self.row is not None:
            self.cell = {name: int(attrs[name]) for name in ('colspan', 'rowspan')
                         if attrs.get(name) and attrs[name].isascii() and attrs[name].isdigit()}
        elif tag == 'br' or (self.cell is not None and tag in BLOCK_TAGS | {'td', 'tr', 'th'}):
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if self.hidden_tag:
            if tag == self.hidden_tag:
                self.hidden_depth -= 1
                if not self.hidden_depth:
                    self.hidden_tag = None
            return

        if tag == 'table' and self.table_depth:
            self.table_depth -= 1
            if not self.table_depth:
                if self.rows:
                    self.add_block('table', rows=self.rows)
                self.rows = []
        elif self.table_depth == 1 and tag in {'td', 'th'} and self.cell is not None:
            self.row.append({'text': clean_text(self.parts), **self.cell})
            self.parts.clear()
            self.cell = None
        elif self.table_depth == 1 and tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif not self.table_depth and tag in BLOCK_TAGS:
            self.flush_text()

    def handle_data(self, data):
        if not self.hidden_tag and (not self.table_depth or self.cell is not None):
            self.parts.append(data)


def read_html(path):
    data = path.read_bytes()
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('cp1252')


def extract_filing(filing):
    parser = FilingParser()
    parser.feed(read_html(Path(filing['local_path'])))
    parser.close()
    parser.flush_text()
    if not parser.blocks:
        raise ValueError(f"No filing content found in {filing['local_path']}")

    source_url = filing['source_url']
    document_id = f"{filing['ticker']}-{filing['fiscal_year_end']}-{filing['form']}"
    return [
        {
            **filing,
            'document_id': document_id,
            'block_id': f'{document_id}-{number:04d}',
            'citation_url': f"{source_url}#{quote(block['anchor'])}" if block['anchor'] else source_url,
            **block,
        }
        for number, block in enumerate(parser.blocks, start=1)
    ]


def main():
    with Path('filings.csv').open(encoding='utf-8-sig', newline='') as manifest:
        filings = list(csv.DictReader(manifest))
    if not filings:
        raise ValueError('The filing manifest is empty')

    output = Path('data/processed/filing_blocks.jsonl')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            for filing in filings:
                blocks = extract_filing(filing)
                for block in blocks:
                    stream.write(json.dumps(block, ensure_ascii=False) + '\n')
                print(f"{filing['ticker']} FY{filing['fiscal_year']}: {len(blocks)} blocks")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
