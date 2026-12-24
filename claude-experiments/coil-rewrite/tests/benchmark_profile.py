"""Verify the shared full-language benchmark profile before collecting scores."""
import hashlib
import json
from pathlib import Path
import subprocess


MANIFEST = ('[package]\nname="benchmark-profile"\nentry="main.coil"\n'
            'source-roots=["."]\n[language]\nstdlib="full"\n')


def verify_full_profile(reference, rewrite, stdlib, prelude, output, environment, rewrite_command="bootstrap-build"):
    """Exercise ambient macro and primitive aliases; explicit fixtures cannot."""
    folder = output / 'profile-check'
    folder.mkdir()
    source = folder / 'main.coil'
    source.write_text('(module benchmark.profile) (defn main [] (-> i64) '
                      '(let [(mut x) 0] (when true (set! x 42)) (load x)))\n')
    (folder / 'Coil.toml').write_text(MANIFEST)
    rows = []
    for label, binary in [('reference', reference), ('rewrite', rewrite)]:
        executable = folder / label
        command = ([str(binary), 'build', 'main.coil', '-O2', '--meta-opt=2',
                    '--backend', 'llvm', '-o', str(executable)] if label == 'reference' else
                   [str(binary), rewrite_command, str(source), 'coil.core', str(folder),
                    str(stdlib), str(prelude), '-O2', '-o', str(executable)])
        built = subprocess.run(command, cwd=folder, env=environment, capture_output=True)
        (folder / (label + '.log')).write_bytes(built.stdout + built.stderr)
        row = {'compiler': label, 'command': command, 'build_exit': built.returncode}
        if built.returncode == 0:
            result = subprocess.run([str(executable)], capture_output=True)
            row.update(program_exit=result.returncode, stdout=result.stdout.decode(),
                       stderr=result.stderr.decode(),
                       executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest())
        rows.append(row)
        (folder / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
        if built.returncode or row.get('program_exit') != 42 or row.get('stdout') or row.get('stderr'):
            raise RuntimeError(f'{label} full-profile check failed; inspect {folder}')
    return rows
