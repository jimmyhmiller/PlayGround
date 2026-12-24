#!/usr/bin/env python3
"""Matched-O2 generated runtime diagnostics, never a full compatibility gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

from benchmark_profile import MANIFEST, verify_full_profile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(iterations):
    header = '''(module bench)
(defprimitive fetch :load) (defprimitive add :iadd) (defprimitive mul :imul)
(defprimitive xor :ixor) (defprimitive shl :ishl) (defprimitive shr :ishr)
(defprimitive less :icmp-lt) (defprimitive equal :icmp-eq)
(defprimitive band :iand) (defprimitive convert :cast)
(extern printf [(ptr i8) ...] (-> i32))
(defn mix [(x u64)] (-> u64)
  (let [a (xor x (shl x 13)) b (xor a (shr a 7))] (xor b (shl b 17))))
'''
    main = '''(defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64)
 (let [limit (mul (convert u64 argc) LIMIT) (mut i) (: 0 u64) INIT]
   (loop (if (less i limit) (do STEP (set! i (add i 1))) (break)))
   (printf c"%llu\\n" ANSWER) 0))'''.replace('LIMIT', str(iterations))
    return {
        'scalar': header + main.replace('INIT', '(mut state) (convert u64 argc)')
            .replace('STEP', '(set! state (mix state))').replace('ANSWER', '(fetch state)'),
        'aggregate': header + '''(defstruct State [(a u64) (b u64) (c u64) (d u64)])
(defn step [(s State)] (-> State)
 (State :a (mix (.b s)) :b (xor (.c s) (.a s)) :c (add (.d s) (.b s)) :d (mix (.a s))))
''' + main.replace('INIT', '(mut state) (State :a (convert u64 argc) :b 7 :c 11 :d 13)')
            .replace('STEP', '(set! state (step state))').replace('ANSWER', '(xor (.a state) (.d state))'),
        'sum': header + '''(defsum State (Even [(value u64)]) (Odd [(value u64)]))
(defn step [(s State)] (-> State)
 (match s (Even [x] (Odd (mix x))) (Odd [x] (Even (mix (add x 1))))))
(defn value [(s State)] (-> u64) (match s (Even [x] x) (Odd [x] x)))
''' + main.replace('INIT', '(mut state) (Even (convert u64 argc))')
            .replace('STEP', '(set! state (step state))').replace('ANSWER', '(value state)'),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--rewrite', required=True, type=Path)
    p.add_argument('--rewrite-command', choices=['bootstrap-build', 'build'], default='bootstrap-build', help='explicit-root backend interface; use build for older rewrite binaries')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--stdlib', required=True, type=Path)
    p.add_argument('--prelude', required=True, type=Path)
    p.add_argument('--pairs', type=int, default=9)
    p.add_argument('--iterations', type=int, default=200000000)
    args = p.parse_args()
    if args.pairs < 3 or args.iterations < 1:
        p.error('at least 3 pairs and a positive iteration count required')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reference, rewrite = args.reference.resolve(), args.rewrite.resolve()
    stdlib, prelude = args.stdlib.resolve(), args.prelude.resolve()
    installed = reference.parent.parent / 'lib' / 'coil'
    if stdlib != (installed / 'stdlib').resolve() or prelude != (installed / 'prelude.coil').resolve():
        p.error('use the installed reference compiler and its matching stdlib/prelude')
    if not stdlib.is_dir() or not prelude.is_file():
        p.error('reference stdlib/prelude not found')
    env = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}
    env.update(COIL_META_CACHE='0', COIL_CT_UNITS='0', COIL_UNITS='')
    report = {'scope': __doc__, 'host': platform.platform(), 'optimization': 'O2',
              'compiler_hashes': {'reference': digest(reference), 'rewrite': digest(rewrite)},
              'sources': {}, 'executables': {}, 'builds': [], 'samples': [], 'pairs': args.pairs,
              'iterations_per_argc': args.iterations, 'prelude_sha256': digest(prelude),
              'rewrite_interface': 'explicit-root backend command ' + args.rewrite_command,
              'language_profile': 'full, selected by original manifest and explicitly loaded by rewrite',
              'stdlib': str(stdlib), 'prelude': str(prelude)}
    def save():
        (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    report['profile_check'] = verify_full_profile(reference, rewrite, stdlib, prelude, out, env, args.rewrite_command)
    save()
    for name, source in fixtures(args.iterations).items():
        folder = out / name
        folder.mkdir()
        src = folder / 'main.coil'
        src.write_text(source + '\n')
        (folder / 'Coil.toml').write_text(MANIFEST)
        report['sources'][name] = digest(src)
        binaries = {}
        report['executables'][name] = {}
        for label in ['reference', 'serial', 'parallel']:
            binary = folder / label
            command = ([str(reference), 'build', 'main.coil', '-O2', '--meta-opt=2',
                        '--backend', 'llvm', '-o', str(binary)] if label == 'reference' else
                       [str(rewrite), args.rewrite_command, str(src), 'coil.core', str(folder), str(stdlib), str(prelude), '-O2',
                        '--llvm-jobs', '1' if label == 'serial' else '4', '-o', str(binary)])
            r = subprocess.run(command, cwd=folder, env=env, capture_output=True)
            (folder / (label + '-build.log')).write_bytes(r.stdout + r.stderr)
            report['builds'].append({'fixture': name, 'compiler': label, 'command': command, 'exit': r.returncode})
            save()
            if r.returncode:
                raise RuntimeError(f'{name}/{label} build failed; see log')
            binaries[label] = binary
            report['executables'][name][label] = digest(binary)
        oracle = None
        # Warm each executable once, then rotate order on every measured round.
        for round_id in range(-1, args.pairs):
            labels = list(binaries)
            offset = max(round_id, 0) % len(labels)
            for label in labels[offset:] + labels[:offset]:
                t = time.perf_counter()
                r = subprocess.run([str(binaries[label]), 'seed'], capture_output=True)
                elapsed = time.perf_counter() - t
                result = (r.returncode, r.stdout, r.stderr)
                if oracle is None:
                    oracle = result
                if result != oracle or r.returncode != 0 or not r.stdout.strip().isdigit() or r.stderr:
                    raise RuntimeError(f'{name}/{label} output mismatch: {result!r} vs {oracle!r}')
                if round_id >= 0:
                    report['samples'].append({'fixture': name, 'round': round_id, 'compiler': label,
                                              'seconds': elapsed, 'stdout': r.stdout.decode()})
                    save()
        assert report['sources'][name] == digest(src)
        assert report['executables'][name] == {label: digest(binary) for label, binary in binaries.items()}
        print(name, 'matched', flush=True)
    report['medians'] = {name: {label: statistics.median(x['seconds'] for x in report['samples']
        if x['fixture'] == name and x['compiler'] == label) for label in ['reference', 'serial', 'parallel']}
        for name in report['sources']}
    assert report['prelude_sha256'] == digest(prelude)
    assert report['compiler_hashes'] == {'reference': digest(reference), 'rewrite': digest(rewrite)}
    report['complete'] = True
    save()
    print(json.dumps(report['medians'], indent=2), flush=True)


if __name__ == '__main__':
    main()
