#!/usr/bin/env python3
"""Reproducible compiler-tree size census; feature equivalence is a separate gate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, **kwargs).stdout


def lines(data):
    return data.split(b'\n')[:-1] if data.endswith(b'\n') else data.split(b'\n') if data else []


def census(data):
    rows = lines(data)
    return {'bytes': len(data), 'physical_lines': len(rows),
            'nonblank_lines': sum(bool(row.strip()) for row in rows),
            'nonblank_nonsemicolon_prefixed_lines': sum(bool(row.strip()) and not row.lstrip().startswith(b';') for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-repo', type=Path, required=True)
    parser.add_argument('--reference-revision', required=True)
    parser.add_argument('--reference-compiler', type=Path, required=True)
    parser.add_argument('--token-counter', type=Path, required=True)
    parser.add_argument('--rewrite-root', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference_repo.resolve()
    rewrite = args.rewrite_root.resolve()
    compiler = args.reference_compiler.resolve()
    counter = args.token_counter.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    revision = run(['git', '-C', str(reference), 'rev-parse', args.reference_revision], text=True).strip()
    paths = run(['git', '-C', str(reference), 'ls-tree', '-r', '--name-only', revision, 'src/compiler'], text=True).splitlines()
    groups = {'original': [(name, run(['git', '-C', str(reference), 'show', f'{revision}:{name}'])) for name in paths if name.endswith('.coil')],
              'rewrite': [(str(path.relative_to(rewrite)), path.read_bytes()) for path in sorted((rewrite / 'src').rglob('*.coil'))]}
    report = {'scope': 'All .coil files under pinned original src/compiler and current rewrite src; Files outside those trees (including stdlib, tests, audit tools, docs and external LLVM/system libraries) are excluded. No backend/tooling modules removed from either compiler tree. This is a tree census, not a feature-equivalent final acceptance result.',
              'reference_revision': revision, 'rewrite_revision': run(['git', '-C', str(rewrite), 'rev-parse', 'HEAD'], text=True).strip(),
              'formatter': {'binary': str(compiler), 'sha256': hashlib.sha256(compiler.read_bytes()).hexdigest(), 'width': 80},
              'token_counter': {'binary': str(counter), 'sha256': hashlib.sha256(counter.read_bytes()).hexdigest(), 'implementation': 'tests/compiler_size_tokens.coil using rewrite.lexer; default reader configuration', 'source_sha256': hashlib.sha256((rewrite / 'tests/compiler_size_tokens.coil').read_bytes()).hexdigest()},
              'metrics': {'nonblank_nonsemicolon_prefixed_lines': 'Excludes empty and semicolon-only comment lines; this does not remove comments inside multiline strings.', 'normalized': 'Same pinned formatter at width80 for both trees, preserving comments and string contents.', 'tokens': 'Lexical tokens including delimiters/prefixes, excluding comments and whitespace; each string is one token.', 'top_level_lists': 'Opening delimiters encountered at nesting depth zero, excluding strings and comments.'},
              'non_coil_files_in_compiler_trees': {'original': [name for name in paths if not name.endswith('.coil')], 'rewrite': [str(path.relative_to(rewrite)) for path in sorted((rewrite / 'src').rglob('*')) if path.is_file() and path.suffix != '.coil']},
              'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'files': [], 'totals': {}, 'complete': False}
    for label, files in groups.items():
        for name, data in files:
            path = output / 'sources' / label / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            normalized = run([str(compiler), 'fmt', '--width', '80', '-'], input=data)
            tokens, forms = map(int, run([str(counter), str(path)], text=True).split())
            row = {'group': label, 'path': name, 'sha256': hashlib.sha256(data).hexdigest(), 'raw': census(data),
                   'normalized': census(normalized), 'normalized_sha256': hashlib.sha256(normalized).hexdigest(), 'tokens': tokens, 'top_level_lists': forms}
            report['files'].append(row)
        rows = [row for row in report['files'] if row['group'] == label]
        report['totals'][label] = {'files': len(rows), **{kind: {key: sum(row[kind][key] for row in rows) for key in census(b'')} for kind in ('raw', 'normalized')},
                                  **{key: sum(row[key] for row in rows) for key in ('tokens', 'top_level_lists')}}
        print(label, report['totals'][label], flush=True)
    assert all((rewrite / name).read_bytes() == data for name, data in groups['rewrite'])
    report['rewrite_over_original'] = {kind: {key: report['totals']['rewrite'][kind][key] / value for key, value in report['totals']['original'][kind].items()} for kind in ('raw', 'normalized')}
    report['rewrite_over_original'].update({key: report['totals']['rewrite'][key] / report['totals']['original'][key] for key in ('tokens', 'top_level_lists')})
    assert hashlib.sha256(compiler.read_bytes()).hexdigest() == report['formatter']['sha256']
    assert hashlib.sha256(counter.read_bytes()).hexdigest() == report['token_counter']['sha256']
    report['complete'] = True
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['rewrite_over_original'], indent=2), flush=True)


if __name__ == '__main__':
    main()
