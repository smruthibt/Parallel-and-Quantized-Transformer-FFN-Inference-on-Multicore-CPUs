#!/usr/bin/env python3
"""Assemble the report from report/0?_*.md into one document (D-68).

  .venv/bin/python scripts/build_report.py            # report/report.md, report.html, report.pdf
  .venv/bin/python scripts/build_report.py --no-pdf   # skip the PDF (no Chrome needed)

Steps, in order:
  1. Concatenate the section files in file-name order under a title block. The first file's H1 ("Abstract
     and 1. Introduction") is dropped; every other heading moves down one level, so sections are H2.
  2. Replace citation keys [@key] / [@a; @b] by numbers in order of first citation and append a reference
     list with the cited entries of report/references.md (an unknown key is an error).
  3. Check that every decision D-nn cited in the text has an entry in decisions.md (an unknown number is an
     error). The decisions are not listed in the report (the appendix was removed at the user's request, D-74).
  4. Check the figure and table numbering: every "Figure N" / "Table X.Y" referenced has exactly one caption,
     figures are captioned 1, 2, ... in order and first referenced in that order, every image file exists.
     A violation is an error. So is any semicolon in the assembled text (house style, D-74). Leftover markers ([cite], [check], TODO, `<placeholder>`) are listed as warnings.
  5. Write report/report.md; render report/report.html with markdown-it-py (tables enabled) and the CSS
     below; print report/report.pdf with headless Google Chrome (CSS page boxes give the page numbers).
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / 'report'

TITLE = 'Parallel and Quantized Transformer FFN Inference on Multicore CPUs'
AUTHORS = 'Smruthi Bangalore Thandava Murthy (sbangal6) and Vineeta Vishwas Bhujle (vbhujle)'
VENUE = 'CSC 548 Parallel Systems, Fall 2026, NC State University'

CHROME_CANDIDATES = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser',
]

CITE = re.compile(r'\[(@[\w-]+(?:;\s*@[\w-]+)*)\]')
FENCE = re.compile(r'^\s*```')

CSS = """
@page { size: Letter; margin: 2.0cm 2.1cm 2.2cm 2.1cm;
        @bottom-center { content: counter(page); font: 9pt "Times New Roman", serif; color: #444; } }
html { font: 10.5pt/1.38 "Times New Roman", Times, serif; color: #111; }
body { max-width: 46em; margin: 0 auto; padding: 0 0.5em; }
h1 { font-size: 18pt; text-align: center; margin: 0 0 0.3em; line-height: 1.2; }
.byline { text-align: center; margin: 0 0 1.6em; }
.byline p { margin: 0.1em 0; text-align: center; }
h2 { font-size: 13.5pt; margin: 1.4em 0 0.45em; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 1.1em 0 0.35em; break-after: avoid; }
p { margin: 0.45em 0; text-align: justify; hyphens: auto; }
ul, ol { margin: 0.4em 0; padding-left: 1.6em; }
li { margin: 0.18em 0; }
code { font-family: Menlo, Consolas, monospace; font-size: 0.84em; }
pre { font-size: 7.8pt; line-height: 1.3; background: #f5f5f3; padding: 0.55em 0.8em; border-radius: 3px;
      white-space: pre-wrap; break-inside: avoid; }
pre code { font-size: inherit; }
blockquote { margin: 0.7em 1.5em; font-style: italic; }
table { border-collapse: collapse; margin: 0.8em auto 0.3em; font-size: 8.8pt; line-height: 1.25;
        break-inside: avoid; }
th, td { border-top: 0.5pt solid #999; border-bottom: 0.5pt solid #999; padding: 0.2em 0.45em;
         text-align: left; vertical-align: top; }
thead th { border-top: 1pt solid #111; border-bottom: 0.8pt solid #111; }
tbody tr:last-child td { border-bottom: 1pt solid #111; }
p.figure { text-align: center; margin: 1em 0 0.2em; break-after: avoid; break-inside: avoid; }
p.figure img { max-width: 100%; max-height: 8.6in; }
p.caption { font-size: 9pt; line-height: 1.3; margin: 0.25em 0 1em; text-align: justify; }
table + p.caption { break-before: avoid; }
.references p { text-align: left; padding-left: 2.2em; text-indent: -2.2em; margin: 0.25em 0; font-size: 9.5pt; }
a { color: inherit; text-decoration: none; }
"""


def split_fences(text):
    """Yield (line, in_code) for each line, tracking ``` fences."""
    in_code = False
    for line in text.split('\n'):
        if FENCE.match(line):
            yield line, True
            in_code = not in_code
            continue
        yield line, in_code


def adjust_headings(text, first):
    out, dropped = [], False
    for line, code in split_fences(text):
        if not code and line.startswith('#'):
            if first and not dropped and line.startswith('# '):
                dropped = True        # "# Abstract and 1. Introduction": its H2s are the sections
                continue
            if not first:
                line = '#' + line
        out.append(line)
    return '\n'.join(out).strip('\n')


def load_references():
    refs = {}
    for line in (REPORT / 'references.md').read_text().splitlines():
        m = re.match(r'\[@([\w-]+)\]\s+(.+)', line)
        if m:
            if m.group(1) in refs:
                sys.exit(f'references.md: duplicate key {m.group(1)}')
            refs[m.group(1)] = m.group(2).strip()
    return refs


def number_citations(body, refs):
    order = []
    errors = []

    def sub(m):
        nums = []
        for key in re.findall(r'@([\w-]+)', m.group(1)):
            if key not in refs:
                errors.append(key)
                continue
            if key not in order:
                order.append(key)
            nums.append(order.index(key) + 1)
        return '[' + ', '.join(str(n) for n in sorted(nums)) + ']'

    lines = []
    for line, code in split_fences(body):
        lines.append(line if code else CITE.sub(sub, line))
    if errors:
        sys.exit('unknown citation keys: ' + ', '.join(sorted(set(errors))))
    return '\n'.join(lines), order


def reference_list(order, refs):
    out = ['## References', '', '<div class="references">', '']
    for i, key in enumerate(order, 1):
        text = re.sub(r'(?<![<(])(https?://\S+)', r'<\1>', refs[key])
        out += [f'[{i}] {text}', '']
    out += ['</div>']
    return '\n'.join(out)


def check_decisions(body):
    titles = {}
    for line in (ROOT / 'decisions.md').read_text().splitlines():
        m = re.match(r'###\s+D-(\d\d):\s*(.+)', line)
        if m:
            titles[int(m.group(1))] = m.group(2).strip()
    cited = sorted({int(n) for n in re.findall(r'\bD-(\d\d)\b', body)})
    missing = [n for n in cited if n not in titles]
    if missing:
        sys.exit('decisions cited but not in decisions.md: ' + ', '.join(f'D-{n:02d}' for n in missing))
    return cited


def check_numbering(body):
    errors, warnings = [], []
    prose = '\n'.join(line for line, code in split_fences(body) if not code)
    fig_caps = [int(n) for n in re.findall(r'^\*Figure (\d+):', prose, re.M)]
    tab_caps = re.findall(r'^\*Table (\d+\.\d+):', prose, re.M)
    if fig_caps != list(range(1, len(fig_caps) + 1)):
        errors.append(f'figure captions out of order: {fig_caps}')
    for kind, caps in (('Table', tab_caps), ('Figure', [str(n) for n in fig_caps])):
        dup = sorted({c for c in caps if caps.count(c) > 1})
        if dup:
            errors.append(f'{kind} captioned more than once: {dup}')
    # references to figures: "Figure 1", "Figures 1, 2, 4 and 5"
    refs = []
    for m in re.finditer(r'\bFigures?\s+(\d+(?:(?:,\s+|\s+and\s+)\d+)*)', prose):
        if prose[max(0, m.start() - 1)] == '*':   # the caption itself
            continue
        refs += [int(n) for n in re.findall(r'\d+', m.group(1))]
    first = []
    for n in refs:
        if n not in first:
            first.append(n)
    if first != sorted(first):
        errors.append(f'figures first referenced in the order {first}; number them in that order')
    for n in set(refs) - set(fig_caps):
        errors.append(f'Figure {n} is referenced but has no caption')
    for n in set(fig_caps) - set(refs):
        errors.append(f'Figure {n} is never referenced in the text')
    tab_refs = set()
    for m in re.finditer(r'\bTables?\s+(\d+\.\d+(?:(?:,\s+|\s+and\s+)\d+\.\d+)*)', prose):
        if prose[max(0, m.start() - 1)] == '*':
            continue
        tab_refs |= set(re.findall(r'\d+\.\d+', m.group(1)))
    for t in sorted(tab_refs - set(tab_caps)):
        errors.append(f'Table {t} is referenced but has no caption')
    for t in sorted(set(tab_caps) - tab_refs):
        warnings.append(f'Table {t} is never referenced in the text')
    for src in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', prose):
        if not (REPORT / src).resolve().exists():
            errors.append(f'image not found: {src}')
    for pat, what in ((r'\[cite\]', '[cite]'), (r'\[check\b', '[check]'), (r'\bTODO\b|\bTBD\b', 'TODO/TBD'),
                      (r'`<[a-z][a-z ]*>`', 'placeholder')):
        for m in re.finditer(pat, prose):
            line = prose.count('\n', 0, m.start()) + 1
            warnings.append(f'{what} left at report.md line ~{line}: {prose[m.start():m.end() + 30].splitlines()[0]}')
    # house style: no semicolons anywhere the reader sees, code blocks included (citation lists are numbered by now)
    for i, line in enumerate(body.splitlines(), 1):
        if ';' in line:
            errors.append(f'semicolon at report.md line {i} (house style: none): {line.strip()[:80]}')
    return errors, warnings


def assemble():
    files = sorted(REPORT.glob('0[0-9]_*.md'))
    if not files:
        sys.exit('no section files in report/')
    parts = [adjust_headings(f.read_text(), first=(i == 0)) for i, f in enumerate(files)]
    body = '\n\n'.join(parts)
    refs = load_references()
    body, order = number_citations(body, refs)
    cited = check_decisions(body)
    head = '\n'.join([f'# {TITLE}', '', '<div class="byline">', '', f'**{AUTHORS}**', '', VENUE,
                      '', '</div>'])
    doc = '\n\n'.join([head, body, reference_list(order, refs)]) + '\n'
    errors, warnings = check_numbering(doc)
    return doc, files, order, cited, errors, warnings


def render_html(doc):
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        print('markdown-it-py not installed (use .venv/bin/python): HTML and PDF skipped')
        return None
    md = MarkdownIt('commonmark', {'html': True}).enable('table')
    out = md.render(doc)
    out = re.sub(r'<p>(<img [^>]+>)</p>', r'<p class="figure">\1</p>', out)
    out = re.sub(r'<p><em>((?:Figure|Table) [\d.]+:)', r'<p class="caption"><em>\1', out)
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<title>{html.escape(TITLE)}</title>\n<style>{CSS}</style>\n</head>\n<body>\n{out}</body>\n</html>\n')


def find_chrome():
    for c in CHROME_CANDIDATES:
        path = c if os.path.isabs(c) else shutil.which(c)
        if path and os.path.exists(path):
            return path
    return None


def print_pdf(html_path, pdf_path):
    chrome = find_chrome()
    if not chrome:
        print('no Chrome/Chromium found: PDF skipped')
        return False
    cmd = [chrome, '--headless', '--disable-gpu', '--no-pdf-header-footer', '--allow-file-access-from-files',
           f'--print-to-pdf={pdf_path}', html_path.as_uri()]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                            timeout=180)
    if result.returncode != 0 or not pdf_path.exists():
        print(result.stderr[-2000:])
        sys.exit(f'Chrome failed (exit {result.returncode})')
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--no-pdf', action='store_true', help='write report.md and report.html only')
    args = ap.parse_args()
    doc, files, order, cited, errors, warnings = assemble()
    for w in warnings:
        print('warning:', w)
    if errors:
        for e in errors:
            print('error:', e)
        sys.exit(1)
    md_path = REPORT / 'report.md'
    md_path.write_text(doc)
    print(f'wrote {md_path.relative_to(ROOT)}: {len(files)} sections, {len(order)} references, '
          f'{len(cited)} decisions cited (all in decisions.md), {len(doc.split())} words')
    page = render_html(doc)
    if page is None:
        return
    html_path = REPORT / 'report.html'
    html_path.write_text(page)
    print(f'wrote {html_path.relative_to(ROOT)}')
    if not args.no_pdf:
        pdf_path = REPORT / 'report.pdf'
        if print_pdf(html_path, pdf_path):
            print(f'wrote {pdf_path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
