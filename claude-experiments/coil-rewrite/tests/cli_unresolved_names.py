from pathlib import Path
import os, json, subprocess, tempfile, argparse
# Unresolved-name diagnostics (src/unresolved_names.coil): each fixture under
# fixtures/unresolved is checked by both compilers, as is each project below.
# The exit status and the whole of stderr (message, hint and source frame) must
# match the reference's. Every case has a single error: the rewrite reports the
# first error of a compile, the reference every error.
p = argparse.ArgumentParser()
p.add_argument('--reference', type=Path, required=True)
p.add_argument('--candidate', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
fixtures = Path(__file__).parent / 'fixtures/unresolved'
E = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}
E.update(COIL_META_CACHE='0', COIL_CT_UNITS='0', COIL_UNITS='', COIL_BALANCE_LOG='0')

def project(name, files):
    toml = '[package]\nname = "%s"\nentry = "src/main.coil"\n' % name
    return dict({'Coil.toml': toml}, **{'src/' + k: v for k, v in files.items()})

# (case, files, command run in the case's directory)
PROJECTS = [
    ('removed-qualified-name', project('renamed', {
        'main.coil': '(module renamed.main)\n(defn main [] (-> i64) 0)\n',
        'tally.coil': '(module renamed.tally)\n(import "coil.hashmap" :as hm)\n(import "coil.alloc" :use [malloc-allocator])\n\n'
                      '(defn total [(m (mut (hm/HashMap i64 i64)))] (-> i64)\n'
                      '  (let [(mut seen) (hm/hm-new [i64 i64] (malloc-allocator) (hm/i64-keyops))\n        (mut sum) 0]\n'
                      '    sum))\n'}), ['check', 'src/tally.coil']),
    ('removed-name-through-use-all-and-rename', project('renamed', {
        'main.coil': '(module renamed.main)\n(defn main [] (-> i64) 0)\n',
        'size.coil': '(module renamed.size)\n(import "coil.hashmap" :use * :rename [[hm-cap capacity]])\n\n'
                     '(defn size [(m (HashMap i64 i64))] (-> i64) (+ (hm-len m) (capacity m)))\n'}), ['check', 'src/size.coil']),
    ('removed-name-in-use-list', project('renamed', {
        'main.coil': '(module renamed.main)\n(import "coil.args" :use [args-count])\n(defn main [] (-> i64) 0)\n'}), ['check']),
    ('unbound-in-a-dependency', dict({'Coil.toml': '[package]\nname = "broken-project"\nentry = "src/main.coil"\nsource-roots = ["src"]\n'},
        **{'src/main.coil': '(module broken-project)\n(import "broken-dependency")\n(defn main [] (-> i64) (+ 40 2))\n',
           'src/dependency.coil': '(module broken-dependency)\n(defn broken [] (-> i64) missing)\n'}), ['check']),
    ('private-name', project('pj', {
        'lib.coil': '(module pj.lib)\n(export shown)\n(defn shown [] (-> i64) 1)\n(defn hidden [] (-> i64) 2)\n',
        'main.coil': '(module pj.main)\n(import "pj.lib" :as lib)\n(defn main [] (-> i64) (+ (lib/hidden) 0))\n'}), ['check']),
    ('import-suggestion-from-the-project', project('pj', {
        'other.coil': '(module pj.other)\n(defn helper-fn [(x i64)] (-> i64) x)\n',
        'main.coil': '(module pj.main)\n(defn main [] (-> i64) (helper-fn 1))\n'}), ['check']),
]

rows = []
with tempfile.TemporaryDirectory(prefix='coil-unresolved-', dir=args.output.parent.resolve()) as folder:
    folder = Path(folder)
    # Stored as .coil.in: they are deliberately broken programs (some use removed
    # library names), and the rewrite's own source roots must not index them.
    cases = [(source.name[:-len('.coil.in')], {source.name[:-len('.in')]: source.read_text()}, ['check', source.name[:-len('.in')]])
             for source in sorted(fixtures.glob('*.coil.in'))]
    for case, files, command in cases + PROJECTS:
        pair = []
        for name, binary in [('reference', args.reference.resolve()), ('rewrite', args.candidate.resolve())]:
            d = folder / (case + '-' + name)
            for path, text in files.items():
                (d / path).parent.mkdir(parents=True, exist_ok=True)
                (d / path).write_text(text)
            r = subprocess.run([str(binary), *command], cwd=d, env=E, capture_output=True, timeout=300)
            pair.append(dict(compiler=name, exit=r.returncode,
                             stderr=r.stderr.decode().replace(str(d.resolve()), '<case>').replace(str(d), '<case>')))
        match = pair[0]['exit'] == pair[1]['exit'] and pair[0]['stderr'] == pair[1]['stderr']
        rows.append(dict(case=case, observations=pair, match=match))
        args.output.write_text(json.dumps(rows, indent=2))
        print(case, match, [(o['exit'], (o['stderr'].splitlines() or [''])[0][:110]) for o in pair], flush=True)
print(len(rows), 'cases;', sum(r['match'] for r in rows), 'match')
assert all(r['match'] for r in rows), sorted(r['case'] for r in rows if not r['match'])
