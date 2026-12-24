#!/usr/bin/env python3
"""Cold original/rewrite builds on supported fixtures; not full acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

from benchmark_profile import MANIFEST, verify_full_profile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def toolchain_metadata(binaries):
    config = shutil.which('llvm-config')
    dependencies = {}
    if platform.system() == 'Darwin':
        for label, binary in binaries.items():
            dependencies[label] = subprocess.check_output(['otool', '-L', str(binary)], text=True)
    return {'llvm_version': subprocess.check_output([config, '--version'], text=True).strip() if config else None,
            'linked_libraries': dependencies,
            'compiler_binary_optimization': 'supplied binaries; bootstrap optimization must be verified independently'}


def fixtures(size):
    return {
        'scalar': '(module bench) (defprimitive add :iadd) '
                  '(defn main [] (-> i64) (add 40 2))',
        'helpers': '(module bench) (defprimitive add :iadd) '
                   + '\n'.join(f'(defn h{i} [(x i64)] (-> i64) (add x 1))'
                               for i in range(size))
                   + '(defn main [] (-> i64) (h0 41))',
        'generic': '(module bench) (defn identity [T] [(x T)] (-> T) x) '
                   '(defn main [] (-> i64) (identity 42))',
        'macros': '(module bench) '
                  + '\n'.join(f"(defn m{i} [] (-> Code) '{i})" for i in range(size))
                  + '(defn main [] (-> i64) (do '
                  + ' '.join(f'(m{i})' for i in range(size)) + ' 42))',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--rewrite', type=Path, required=True)
    parser.add_argument('--rewrite-command', choices=['bootstrap-build', 'build'], default='bootstrap-build', help='explicit-root backend interface; use build for older rewrite binaries')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stdlib', type=Path, required=True)
    parser.add_argument('--prelude', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=7)
    parser.add_argument('--size', type=int, default=64)
    args = parser.parse_args()
    if args.pairs < 1 or args.size < 1:
        parser.error('pairs and size must be positive')
    binaries = {'reference': args.reference.resolve(), 'rewrite': args.rewrite.resolve()}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stdlib, prelude = args.stdlib.resolve(), args.prelude.resolve()
    installed = binaries['reference'].parent.parent / 'lib' / 'coil'
    if stdlib != (installed / 'stdlib').resolve() or prelude != (installed / 'prelude.coil').resolve():
        parser.error('use the installed reference compiler and its matching stdlib/prelude')
    if not stdlib.is_dir() or not prelude.is_file():
        parser.error('reference stdlib/prelude not found')
    controlled = {'COIL_META_CACHE': '0', 'COIL_CT_UNITS': '0', 'COIL_UNITS': ''}
    environment = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}
    environment.update(controlled)
    report = {'scope': 'small fixtures with matched full ambient profile; general compatibility and performance acceptance unproven',
              'host': platform.platform(), 'machine': platform.machine(),
              'reference_version': subprocess.check_output(
                  [str(binaries['reference']), '--version'], text=True).strip(),
              'binary_sha256': {k: digest(v) for k, v in binaries.items()},
              'toolchain': toolchain_metadata(binaries), 'prelude_sha256': digest(prelude),
              'rewrite_interface': 'explicit-root backend command ' + args.rewrite_command,
              'language_profile': 'full, selected by original manifest and explicitly loaded by rewrite',
              'stdlib': str(stdlib), 'prelude': str(prelude),
              'target_optimization': 'O2', 'meta_optimization': 'O2',
              'debug_checks': False, 'backend': 'LLVM',
              'cache_policy': 'fresh process/output; meta cache and CT units disabled; same full standard core',
              'environment_overrides': controlled, 'os_page_cache_flushed': False,
              'rss_unit': 'bytes on macOS, KiB on Linux', 'samples': [], 'sources': {}}
    report['profile_check'] = verify_full_profile(binaries['reference'], binaries['rewrite'], stdlib, prelude, output, environment, args.rewrite_command)
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, source in fixtures(args.size).items():
        folder = output / name
        folder.mkdir()
        path = folder / 'main.coil'
        path.write_text(source + '\n')
        (folder / 'Coil.toml').write_text(MANIFEST)
        report['sources'][name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        for pair in range(args.pairs):
            for label in (('reference', 'rewrite') if pair % 2 == 0 else ('rewrite', 'reference')):
                executable = folder / f'{pair}-{label}'
                command = ([str(binaries[label]), 'build', 'main.coil', '-O2', '--meta-opt=2',
                            '--backend', 'llvm', '-o', str(executable)] if label == 'reference' else
                           [str(binaries[label]), args.rewrite_command, str(path), 'coil.core', str(folder), str(stdlib), str(prelude),
                            '-O2', '-o', str(executable)])
                cache = folder / f'cache-{pair}-{label}'
                cache.mkdir()
                sample_env = dict(environment, XDG_CACHE_HOME=str(cache))
                with (folder / f'{pair}-{label}.log').open('wb') as log:
                    start = time.perf_counter()
                    child = subprocess.Popen(command, cwd=folder, env=sample_env,
                                             stdout=log, stderr=subprocess.STDOUT)
                    _, status, usage = os.wait4(child.pid, 0)
                    elapsed = time.perf_counter() - start
                    child.returncode = os.waitstatus_to_exitcode(status)
                if child.returncode:
                    raise RuntimeError(f'{name}/{pair}-{label} failed; inspect its log')
                result = subprocess.run([str(executable)], capture_output=True)
                if result.returncode != 42 or result.stdout or result.stderr:
                    raise RuntimeError(f'{name}/{pair}-{label}: unexpected program result {result}')
                report['samples'].append({'fixture': name, 'pair': pair, 'compiler': label,
                    'command': command, 'wall_seconds': elapsed,
                    'cpu_seconds': usage.ru_utime + usage.ru_stime,
                    'peak_rss': usage.ru_maxrss, 'program_status': result.returncode})
                (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
        assert report['sources'][name]['sha256'] == digest(path)
        print(f'{name}: {args.pairs} pairs passed', flush=True)
    report['medians'] = {name: {label: {metric: statistics.median(
        row[metric] for row in report['samples'] if row['fixture'] == name and row['compiler'] == label)
        for metric in ('wall_seconds', 'cpu_seconds', 'peak_rss')} for label in binaries}
        for name in report['sources']}
    assert report['binary_sha256'] == {label: digest(binary) for label, binary in binaries.items()}
    assert report['prelude_sha256'] == digest(prelude)
    report['complete'] = True
    (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['medians'], indent=2), flush=True)


if __name__ == '__main__':
    main()
