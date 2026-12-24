#!/usr/bin/env python3
"""Compare two rewrite binaries on identical fresh macro builds, not original Coil."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--before-command', choices=['bootstrap-build', 'build'], default='bootstrap-build')
    parser.add_argument('--after-command', choices=['bootstrap-build', 'build'], default='bootstrap-build')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=7)
    parser.add_argument('--macros', type=int, default=32)
    parser.add_argument('--helpers', type=int, default=256)
    args = parser.parse_args()
    if args.pairs < 1 or args.macros < 1 or args.helpers < 0:
        parser.error('pairs/macros must be positive and helpers must be nonnegative')
    binaries = {'before': args.before.resolve(), 'after': args.after.resolve()}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'main.coil'
    text = '(module bench)\n'
    text += '\n'.join(f"(defn m{i} [] (-> Code) '{i})" for i in range(args.macros))
    text += '\n(defn main [] (-> i64) (do '
    text += ' '.join(f'(m{i})' for i in range(args.macros)) + ' 42))\n'
    text += '\n'.join(f'(defn helper{i} [(x i64)] (-> i64) x)' for i in range(args.helpers))
    source.write_text(text + '\n')
    report = {
        'host': platform.platform(),
        'scope': 'within-rewrite regression experiment; not the original-compiler acceptance gate',
        'source_sha256': digest(source),
        'binary_sha256': {key: digest(path) for key, path in binaries.items()},
        'target_optimization': 'O2',
        'compiler_binary_optimization': 'caller must build both compiler binaries at matching optimization',
        'fresh_outputs': True,
        'macros': args.macros, 'helpers': args.helpers,
        'rss_unit': 'bytes on macOS; KiB on Linux (wait4 ru_maxrss)',
        'samples': [],
    }
    for pair in range(args.pairs):
        order = ('before', 'after') if pair % 2 == 0 else ('after', 'before')
        for label in order:
            executable = output / f'{pair}-{label}'
            cmd = [str(binaries[label]), args.before_command if label == 'before' else args.after_command, str(source), '-', str(output),
                   '-o', str(executable), '-O2']
            with (output / f'{pair}-{label}.log').open('wb') as log:
                start = time.perf_counter()
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                _, status, usage = os.wait4(child.pid, 0)
                elapsed = time.perf_counter() - start
                child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise RuntimeError(f'{label} build failed; see {pair}-{label}.log')
            result = subprocess.run([str(executable)], capture_output=True)
            if result.returncode != 42:
                raise RuntimeError(f'{label} executable returned {result.returncode}, expected 42')
            report['samples'].append({
                'pair': pair, 'compiler': label, 'command': cmd,
                'wall_seconds': elapsed,
                'cpu_seconds': usage.ru_utime + usage.ru_stime,
                'peak_rss': usage.ru_maxrss,
                'program_status': result.returncode,
            })
            (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    report['medians'] = {
        label: {
            key: statistics.median(s[key] for s in report['samples'] if s['compiler'] == label)
            for key in ('wall_seconds', 'cpu_seconds', 'peak_rss')
        } for label in binaries
    }
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['medians'], indent=2))


if __name__ == '__main__':
    main()
