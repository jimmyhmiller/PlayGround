"""`coil dump-ast` .. `dump-mono`: the stage dumps.

(a) The command surface, compared exactly with the reference: help, usage,
    argument and flag handling, missing/directory/unreadable inputs, and the
    first error of a stage that fails. Where a stage succeeds its stdout is this
    compiler's own representation, so only the exit status and stderr compare.
(b) Golden dumps: this compiler's dump of each stage of small fixtures, stored
    under tests/fixtures/dumps/expected and compared exactly (--update rewrites
    them).
"""
from pathlib import Path
import argparse, json, os, shutil, subprocess, tempfile

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / 'fixtures/dumps'
CORPUS = HERE.parent.parent.parent / 'build/original-fast-tier/run-rewrite/tests/corpus'
STAGES = ['dump-ast', 'dump-load', 'dump-expand', 'dump-hygiene', 'dump-resolved', 'dump-checked', 'dump-mono']
EXPANDED = STAGES[2:]  # the stages that read --target

p = argparse.ArgumentParser()
for name in ['reference', 'candidate', 'output']: p.add_argument('--' + name, type=Path, required=True)
p.add_argument('--update', action='store_true', help='rewrite the golden dumps from the candidate')
a = p.parse_args(); a.output.parent.mkdir(parents=True, exist_ok=True)
a.reference, a.candidate = a.reference.resolve(), a.candidate.resolve()
E = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}; E['PATH'] = '/opt/homebrew/opt/llvm/bin:' + E['PATH']
rows = []; failures = []

def save(): a.output.write_text(json.dumps(rows, indent=2) + '\n')

def run(binary, args, cwd):
    q = subprocess.run([str(binary), *args], cwd=cwd, env=E, input='', capture_output=True, text=True, timeout=600)
    return dict(stdout=q.stdout, stderr=q.stderr, exit=q.returncode)

def compare(name, args, cwd, stdout=True):
    """Both compilers on ARGS: exit status and stderr always, stdout when STDOUT."""
    row = dict(case=name, argv=args, reference=run(a.reference, args, cwd), candidate=run(a.candidate, args, cwd))
    keys = ['exit', 'stderr'] + (['stdout'] if stdout else [])
    row['exact'] = all(row['reference'][k] == row['candidate'][k] for k in keys)
    if not stdout:
        for side in ['reference', 'candidate']: row[side]['stdout'] = '<%d bytes>' % len(row[side]['stdout'])
    rows.append(row); save()
    if not row['exact']: failures.append(name)

with tempfile.TemporaryDirectory(prefix='cli-dumps-') as temporary:
    root = Path(temporary).resolve()
    shutil.copytree(FIXTURES / 'errors', root / 'errors')
    shutil.copytree(FIXTURES / 'project', root / 'project')
    (root / 'empty').mkdir()
    (root / 'ok').mkdir(); (root / 'ok/ok.coil').write_text('(defn main [] (-> i32) 0)\n')
    (root / 'unread').mkdir(); unreadable = root / 'unread/unread.coil'
    unreadable.write_text('(defn main [] (-> i32) 0)\n'); unreadable.chmod(0)
    ok = 'ok/ok.coil'
    # (a) The command surface.
    for stage in STAGES:
        surface = [[], ['--help'], ['-h'], [ok, '--help'], ['--', ok], ['missing.coil'], ['empty'], ['project'],
                   ['unread/unread.coil'], ['--use'], [ok, '--target'], [ok, '-o']]
        if stage in EXPANDED: surface.append(['--target', 'bogus', ok])
        for args in surface: compare(stage + ' ' + ' '.join(args), [stage, *args], root)
        # Flags a stage reads or ignores, as the reference does.
        flags = [['--use', 'coil.fmt', ok], ['--use', 'nope.mod', ok], ['--target', 'x86_64-unknown-linux-gnu', ok],
                 ['-O2', ok], ['--bogus', ok], [ok, 'extra']]
        if stage not in EXPANDED: flags.append(['--target', 'bogus', ok])
        for args in flags: compare(stage + ' ' + ' '.join(args), [stage, *args], root, stdout=False)
        # A stage that fails is its first error, on stdout. dump-ast parses only;
        # the loading stages fail on what loading finds.
        for path in sorted((root / 'errors').iterdir()):
            source = 'errors/' + path.name
            reads = path.name in ('read.coil', 'escape.coil')
            loads = reads or path.name == 'missing.coil'
            failed = reads if stage == 'dump-ast' else loads if stage in ('dump-load', 'dump-expand', 'dump-resolved') else True
            exact = failed and not (stage == 'dump-load' and path.name == 'missing.coil')
            compare(stage + ' ' + source, [stage, source], root, stdout=exact)
        for path in sorted(CORPUS.glob('*.coil')):
            compare(stage + ' corpus/' + path.name, [stage, str(path)], CORPUS, stdout=False)
    unreadable.chmod(0o644)

    # (b) Golden dumps of the fixtures, with their location written <root>.
    shutil.copytree(FIXTURES / 'bare', root / 'bare'); shutil.copy(FIXTURES / 'literals.coil', root / 'literals.coil')
    goldens = [(stage, 'bare', 'src/main.coil') for stage in STAGES] + [('dump-ast', '.', 'literals.coil')]
    for stage, cwd, source in goldens:
        name = '%s-%s.txt' % (Path(source).stem, stage)
        first = run(a.candidate, [stage, source], root / cwd); second = run(a.candidate, [stage, source], root / cwd)
        text = first['stdout'].replace(str(root), '<root>')
        expected = FIXTURES / 'expected' / name
        if a.update and first['exit'] == 0: expected.write_text(text)
        row = dict(case='golden ' + name, exit=first['exit'], stderr=first['stderr'],
                   deterministic=first == second, exact=expected.exists() and expected.read_text() == text)
        row['exact'] = row['exact'] and row['deterministic'] and first['exit'] == 0 and first['stderr'] == ''
        rows.append(row); save()
        if not row['exact']: failures.append(row['case'])

print(len(rows), 'dump contracts;', len(rows) - len(failures), 'exact')
for name in failures: print('MISMATCH', name)
raise SystemExit(1 if failures else 0)
