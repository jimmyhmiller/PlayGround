"""Native C preparation correctness; no scored performance measurements."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,tempfile
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);o=p.parse_args();o.output.parent.mkdir(parents=True,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+env['PATH'])
base='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n'
coil='(module app.main) (extern native_answer [] (-> i64)) (defn main [] (-> i64) (native_answer))'
rows=[]
with tempfile.TemporaryDirectory(prefix='native-c-correctness-',dir=o.output.parent.resolve()) as temp:
 for label,binary in [('reference',o.reference.resolve()),('candidate',o.candidate.resolve())]:
  folder=Path(temp)/label;folder.mkdir();(folder/'src').mkdir();(folder/'src/main.coil').write_text(coil)
  def manifest(source='native.c',includes=(),flags=()):
   (folder/'Coil.toml').write_text(base+'[cc]\nsources='+json.dumps([source])+'\ninclude-dirs='+json.dumps(list(includes))+'\nflags='+json.dumps(list(flags))+'\n')
  def build(name,expected,extraenv=None):
   r=subprocess.run([str(binary),'build','src/main.coil','-o','program','--quiet'],cwd=folder,env={**env,**(extraenv or {})},capture_output=True,timeout=120)
   run=None
   if r.returncode==0:run=subprocess.run([str(folder/'program')],cwd=folder,capture_output=True,timeout=10).returncode
   observation=dict(compiler=label,name=name,exit=r.returncode,run=run,stdout=r.stdout.decode(),stderr=r.stderr.decode(),expected=expected)
   rows.append(observation);o.output.write_text(json.dumps(rows,indent=2)+'\n');assert (r.returncode,run)==expected,observation
  source="native ' ;.c";inc="include ' ;";(folder/inc).mkdir();header=folder/inc/'value.h';header.write_text('#define VALUE 42\n');(folder/source).write_text('#include "value.h"\nlong long native_answer(void) { return VALUE; }\n');manifest(source,[inc]);build('literal-source-and-include-paths',(0,42))
  metadata=header.stat();header.write_text('#define VALUE 19\n');os.utime(header,ns=(metadata.st_atime_ns,metadata.st_mtime_ns));build('header-content-changed-same-mtime',(0,19))
  old_program=hashlib.sha256((folder/'program').read_bytes()).hexdigest();old_objects={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (folder/'.coil/build/native').rglob('source.o')};(folder/source).write_text('not valid C { )');build('C-failure-preserves-published-output',(1,None));assert old_program==hashlib.sha256((folder/'program').read_bytes()).hexdigest();assert old_objects=={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (folder/'.coil/build/native').rglob('source.o')}
  (folder/'native.c').write_text('long long native_answer(void) { return VALUE; }\n');manifest(flags=['-DVALUE=1','-DVALUE=42']);build('ordered-flags',(0,42));manifest(flags=['-DVALUE=42','-DVALUE=1']);build('reversed-flags',(0,42 if label=='reference' else 1)) # Reported original cache-order bug.
  for special in ['#','$']:
   name='native'+special+'name.c';(folder/name).write_text('long long native_answer(void) { return 42; }\n');manifest(name);build('make-escaped-path-'+special,(1,None) if label=='reference' else (0,42))
   if label=='reference':assert 'cannot record native build inputs' in rows[-1]['stderr']
  fake=folder/'bin';fake.mkdir();clang=fake/'clang';clang.write_text('#!/bin/sh\ncase "$1" in --version) echo fake-clang;; *) echo native.c: deliberate-tool-failure >&2; exit 37;; esac\n');clang.chmod(0o755);manifest(flags=['-DVALUE=7']);build('tool-failure-status',(37,None),{'PATH':str(fake)+':'+env['PATH']})
print(len(rows),'native C observations passed; original flag-order bug retained as an explicit oracle difference')
