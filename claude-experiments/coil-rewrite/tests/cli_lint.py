"""Compare `coil lint` (and `coil verify`) with a pinned reference compiler.

Each case runs in the same fresh directory for both compilers; exit status,
stdout, stderr and the files left behind must match byte for byte. `--verbose`
lines carry wall-clock times, so their seconds are normalized before comparing.
"""
from pathlib import Path
import argparse, json, os, re, shutil, subprocess, sys, tempfile

p = argparse.ArgumentParser(description='Compare lint CLI results and file effects against a pinned original compiler.')
p.add_argument('--candidate', type=Path, required=True)
p.add_argument('--reference', type=Path, required=True)
p.add_argument('--output', default='build/lint-cli-results.json')
p.add_argument('--only', default='')
args = p.parse_args()
output = Path(args.output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
owned = tempfile.TemporaryDirectory(prefix='coil-lint-', dir=output.parent)
base = Path(owned.name)
E = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}
E.update(COIL_META_CACHE='0', COIL_CT_UNITS='0', COIL_UNITS='')
cases = []

def add(name, argv, files=None, command='lint', env=None):
    cases.append(dict(name=name, argv=argv, files=files or {}, command=command, env=env or {}))

manifest = '[package]\nname = "demo"\nentry = "src/main.coil"\n'
probe = ('(module lint-fires-probe)\n(import "coil.primitive" :as primitive)\n(defn main [] (-> i64)\n'
         '  (let [(mut x) 0]\n    (primitive/store! x 2)\n    (if (primitive/icmp-ge (primitive/load x) 2) 0 1)))\n')
clean = '(module clean)\n\n(defn main [] (-> i64)\n  (+ 40 2))\n'
legacy = '(module legacy)\n(defn main [] (-> i64) (iadd 40 2))\n'

# the command line
add('no-project', [])
add('unknown-flag', ['--bogus'])
add('max-analyses-zero', ['--max-analyses', '0', 'a.coil'], {'a.coil': clean})
add('max-analyses-bad', ['--max-analyses', 'x', 'a.coil'], {'a.coil': clean})
add('max-analyses-missing', ['--max-analyses'])
add('use-missing', ['--use'])
add('lint-param-missing', ['--lint-param'])
add('lint-param-empty', ['--lint-param', '=v', 'a.coil'], {'a.coil': clean})
add('missing-file', ['missing.coil'])
add('help', ['--help'])

# files with nothing to say
for mode in [[], ['--diff'], ['--fix']]:
    add('clean' + ''.join(mode), ['a.coil', *mode], {'a.coil': clean})

# the syntax preflight
for mode in [[], ['--diff'], ['--fix']]:
    suffix = ''.join(mode)
    add('legacy-op' + suffix, ['a.coil', *mode], {'a.coil': legacy})
    add('legacy-hex' + suffix, ['a.coil', *mode], {'a.coil': '(module hex)\n(defn main [] (-> i64) (let [s "a\\x41b"] 0))\n'})
    add('legacy-char' + suffix, ['a.coil', *mode], {'a.coil': '(module ch)\n(defn main [] (-> i64) (let [c \\a] 0))\n'})
    add('legacy-import-path' + suffix, ['a.coil', *mode],
        {'a.coil': '(module app)\n(import "lib.coil" :as lib)\n(defn main [] (-> i64) (lib/f))\n',
         'lib.coil': '(module app.lib)\n(defn f [] (-> i64) 0)\n'})
    add('legacy-std-import' + suffix, ['a.coil', *mode],
        {'a.coil': '(module app)\n(import "std/math" :use [max])\n(defn main [] (-> i64) (max 0 0))\n'})
    add('legacy-allocator' + suffix, ['a.coil', *mode],
        {'a.coil': '(module app)\n(import "coil.alloc" :use [Allocator])\n(defn f [(a (ptr Allocator))] (-> i64) 0)\n(defn main [] (-> i64) 0)\n'})
    add('legacy-void-free' + suffix, ['a.coil', *mode],
        {'a.coil': '(module app)\n(extern free [(ptr i8)] (-> void))\n(defn f [(p (ptr i8)) (k bool)] (-> i64) (if k 0 (do (free p))))\n(defn main [] (-> i64) 0)\n'})
    add('extern-header' + suffix, ['a.coil', *mode],
        {'a.coil': '(module ext)\n(import "coil.cc" :as cc)\n(extern strlen :cc (cc/C) :header "string.h" [(ptr i8)] (-> u64))\n(defn main [] (-> i64) 0)\n'})
    add('legacy-selective-import' + suffix, ['a.coil', *mode],
        {'a.coil': '(module app)\n(import "coil.math" (max))\n(defn main [] (-> i64) (max 0 0))\n'})

# the semantic rules
for mode in [[], ['--diff'], ['--fix']]:
    suffix = ''.join(mode)
    add('probe' + suffix, ['probe.coil', *mode], {'probe.coil': probe})
    add('cell' + suffix, ['cell.coil', *mode], {'cell.coil': '(module lint-cell-probe)\n(import "coil.primitive" :as primitive)\n(defn main [] (-> i64)\n  (let [h (primitive/alloc-stack (array u32 2))\n        hp (primitive/cast (ptr u32) h)]\n    (store! h [0x11111111 0x22222222])\n    (if (= (load (primitive/index hp 1)) 0x22222222) 0 1)))\n'})
    add('literal-cast' + suffix, ['l.coil', *mode], {'l.coil': '(module lint-literal-cast-probe)\n(import "coil.primitive" :as primitive)\n(defn main [] (-> i64)\n  (let [a (primitive/cast u32 126)\n        b (cast i64 0x7f)\n        c (cast f64 1.5)\n        d (primitive/cast u8 -1)]\n    (println "{} {} {} {}" a b c d)\n    0))\n'})
    add('comment-guard' + suffix, ['c.coil', *mode], {'c.coil': '(module comment-guard)\n(import "coil.primitive" :as primitive)\n(defn main [] (-> i64)\n  (primitive/iadd 1 ; one\n                  2))\n'})
    add('star-import-aliases' + suffix, ['s.coil', '--use', 'coil.lint.import-aliases', *mode],
        {'s.coil': '(module star-probe)\n(import "coil.str" :use *)\n(defn main [] (-> i64)\n  (if (starts-with "hello" "he") 0 1))\n'})
    add('no-star-imports' + suffix, ['s.coil', '--use', 'coil.lint.no-star-imports', *mode],
        {'s.coil': '(module star-probe)\n(import "coil.str" :use *)\n(defn main [] (-> i64)\n  (if (starts-with "hello" "he") 0 1))\n'})
add('alloc-free', ['a.coil'], {'a.coil': '(module lint-alloc-free-probe)\n(import "coil.alloc" :use [free Allocator])\n(defn release [(a (dyn Allocator)) (s (slice u8)) (keep bool)] (-> i64)\n  (if keep\n      0\n      (do\n        (free [u8] a s))))\n(defn main [] (-> i64) 0)\n'})
add('arch-probe', ['a.coil'], {'a.coil': '(module arch-probe)\n(defn arm? [(c Code)] (-> Code) (match (target-arch) (Aarch64 [] `true) (_ `false)))\n(defn main [] (-> i64) (if (arm? 0) 0 1))\n'})
add('two-files', ['a.coil', 'b.coil', '--fix'], {'a.coil': legacy, 'b.coil': probe})
add('max-analyses-one', ['probe.coil', '--fix', '--max-analyses', '1'], {'probe.coil': probe})
add('import-aliases-param', ['s.coil', '--use', 'coil.lint.import-aliases', '--lint-param', 'coil.lint.import-aliases.assume-no-shadow=true', '--diff'],
    {'s.coil': '(module star-probe)\n(import "coil.str" :use *)\n(defn main [] (-> i64)\n  (if (starts-with "hello" "he") 0 1))\n'})

# projects
unused = {
    'Coil.toml': '[package]\nname = "ui"\nentry = "ui/main.coil"\nsource-roots = ["."]\n',
    'ui/h.coil': '(module ui.h)\n(defn f [] (-> i64) 1)\n(defn g [] (-> i64) 2)\n',
    'ui/k.coil': '(module ui.k)\n(defn kk [] (-> i64) 3)\n',
    'ui/m.coil': '(module ui.m)\n(import "coil.primitive" :as primitive)\n(import "ui.k" :use [kk])\n(defn twice [(x Code)] (-> Code) `(primitive/iadd ~x (+ (mhelp) (kk))))\n(defn mhelp [] (-> i64) 1)\n(defn dead-macro [(x Code)] (-> Code) x)\n',
    'ui/d.coil': '(module ui.d)\n(defn d-check [(m Code)] (-> Code) `0)\n(checker d-check)\n',
    'ui/main.coil': '(module ui.main)\n(import "ui.h" :use [f g])\n(import "ui.k" :as k)\n(import "ui.m" :use [twice])\n(import "ui.d")\n(defn main [] (-> i64) (+ (f) (used) (shape-size) (twice 1)))\n(defn dead [] (-> i64) 1)\n(defn ping [(n i64)] (-> i64) (if (> n 0) (pong (- n 1)) 0))\n(defn pong [(n i64)] (-> i64) (if (> n 0) (ping (- n 1)) 1))\n(defn used [] (-> i64) 2)\n(defn tested-only [] (-> i64) 3)\n(deftest tested-only-is-three (assert (= (tested-only) 3)))\n(defsum Shape (Dot) (Box [(w i64)]))\n(defn shape-size [] (-> i64)\n  (let [k1 (Dot) k2 7]\n    (match k1 (Dot [] 0) (Box [w] w))))\n',
}
add('unused-report', ['ui/main.coil', '--use', 'coil.lint.unused'], unused)
add('unused-fix', ['ui/main.coil', '--use', 'coil.lint.unused', '--fix'], unused)
broken = {'Coil.toml': '[package]\nname = "broken-project"\nentry = "src/main.coil"\nsource-roots = ["src"]\n',
          'src/main.coil': '(module broken-project)\n(import "broken-dependency")\n(defn main [] (-> i64) (iadd 40 2))\n',
          'src/dependency.coil': '(module broken-dependency)\n(defn broken [] (-> i64) missing)\n'}
add('broken-project-fix', ['--fix'], broken)
add('broken-project-report', [], broken)
project = {'Coil.toml': manifest, 'src/main.coil': '(module demo)\n(import "demo.util" :as util)\n(defn main [] (-> i64) (util/f))\n',
           'src/util.coil': '(module demo.util)\n(import "coil.primitive" :as primitive)\n(defn f [] (-> i64) (primitive/iadd 40 2))\n'}
for mode in [[], ['--diff'], ['--fix']]:
    add('project' + ''.join(mode), mode, project)
add('project-rules', [], {**project, 'Coil.toml': manifest + '\n[lint]\nrules = ["coil.lint.no-star-imports"]\n',
                          'src/main.coil': '(module demo)\n(import "demo.util" :use *)\n(defn main [] (-> i64) (f))\n'})
add('project-empty', [], {'Coil.toml': '[package]\nname = "demo"\nsource-roots = ["src"]\n'})
add('verify-clean', [], {'Coil.toml': manifest, 'src/main.coil': clean.replace('(module clean)', '(module demo)')}, command='verify')
add('verify-lint-fails', [], {'Coil.toml': manifest, 'src/main.coil': '(module demo)\n\n(defn main [] (-> i64)\n  (iadd 40 2))\n'}, command='verify')
add('verify-no-project', [], command='verify')

# deletions own the comment block above a form, never a banner, and close the seam
dead = ('(module dead)\n\n; ====== helpers ======\n\n;;; Documents dead-one.\n; and more prose\n(defn dead-one [] (-> i64) 1)\n\n'
        '(defn live [] (-> i64) 2)  ; trailing\n\n;; above dead-two\n(defn dead-two [] (-> i64) 3) ; owns this\n\n'
        '(defn main [] (-> i64) (live))\n')
for mode in [[], ['--diff'], ['--fix']]:
    add('dead-definitions' + ''.join(mode), ['d.coil', '--use', 'coil.lint.unused', *mode], {'d.coil': dead})
add('dead-same-line', ['d.coil', '--use', 'coil.lint.unused', '--fix'],
    {'d.coil': '(module dead)\n(defn a [] (-> i64) 1) (defn main [] (-> i64) 0)\n'})
add('unused-binding-fix', ['d.coil', '--use', 'coil.lint.unused', '--fix'],
    {'d.coil': '(module dead)\n(defn main [] (-> i64)\n  (let [x 1\n        y 2]\n    x))\n'})
# nested rewrites take a round per level, or one with composition
add('nested-fix', ['n.coil', '--fix', '--verbose'],
    {'n.coil': '(module nested)\n(import "coil.primitive" :as primitive)\n(defn main [] (-> i64)\n  (primitive/iadd (primitive/iadd (primitive/iadd 1 2) 3) 4))\n'})
add('field-syntax-fix', ['f.coil', '--fix'],
    {'f.coil': '(module fields)\n(import "coil.primitive" :as primitive)\n(defstruct P [(x i64) (y i64)])\n(defn main [] (-> i64)\n  (let [(mut p) (P :x 1 :y 2)]\n    (primitive/store! (primitive/field p x) 5)\n    (load (primitive/field p y))))\n'})
add('match-else-fix', ['m.coil', '--fix'],
    {'m.coil': '(module me)\n(import "coil.match" :use [match-else])\n(defsum S (A) (B) (C))\n(defn f [(s S)] (-> i64) (match-else s (A [] 1) (_ 0)))\n(defn main [] (-> i64) (f (B)))\n'})
add('input-changed', ['a.coil', '--fix'], {'a.coil': probe})

def snapshot(folder):
    out = {}
    for f in sorted(folder.rglob('*')):
        if f.is_file() and '.coil/build' not in str(f):
            out[str(f.relative_to(folder))] = f.read_bytes().decode('utf-8', 'replace')
    return out

def normal(text):
    return re.sub(r'\) \d+\.\ds\n', ') N.Ns\n', text)

rows = []
for case in cases:
    if args.only and args.only not in case['name']:
        continue
    folder = base / case['name']; pair = []
    for label, binary in [('reference', args.reference.resolve()), ('candidate', args.candidate.resolve())]:
        if folder.exists(): shutil.rmtree(folder)
        folder.mkdir()
        for name, text in case['files'].items():
            f = folder / name; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
        r = subprocess.run([str(binary), case['command'], *case['argv']], cwd=folder, env={**E, **case['env']},
                           capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
        pair.append({'compiler': label, 'exit': r.returncode, 'stdout': normal(r.stdout.decode('utf-8', 'replace')),
                     'stderr': normal(r.stderr.decode('utf-8', 'replace')), 'after': snapshot(folder)})
    row = {'case': case, 'observations': pair,
           'matches': all(pair[0][k] == pair[1][k] for k in ['exit', 'stdout', 'stderr', 'after'])}
    rows.append(row); output.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(case['name'], [(x['compiler'], x['exit']) for x in pair], row['matches'], flush=True)
failed = [row['case']['name'] for row in rows if not row['matches']]
print(f"{len(rows) - len(failed)}/{len(rows)} lint CLI comparisons match", flush=True)
if failed:
    print('mismatched:', ' '.join(failed)); sys.exit(1)
