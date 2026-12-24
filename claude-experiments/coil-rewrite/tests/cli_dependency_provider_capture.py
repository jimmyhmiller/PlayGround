"""Native provider output capture; explicit original defect controls."""
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);options=p.parse_args();options.output.parent.mkdir(parents=True,exist_ok=True)
import tempfile,subprocess,os,json,shutil
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_NAMESPACE_ROOTS='src:dep',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH']);rows=[]
with tempfile.TemporaryDirectory(prefix='dep-capture-',dir=options.output.parent.resolve()) as temporary:
 for kind in ['sequence','pkg']:
  folder=Path(temporary)/kind
  for label,compiler in [('reference',options.reference),('candidate',options.candidate)]:
   if folder.exists():shutil.rmtree(folder)
   for d in ['src','dep','native','bin']:(folder/d).mkdir(parents=True,exist_ok=True)
   (folder/'src/main.coil').write_text('(module app.main) (import "dep.api" :as dep) (defn main [] (-> i64) (dep/answer))')
   (folder/'dep/lib.coil').write_text('(module dep.api) (extern native_answer [] (-> i64)) (export answer) (defn answer [] (-> i64) (native_answer))')
   (folder/'native/native.c').write_text('long long native_answer(void) { return 42; }\n')
   subprocess.run(['clang','-c','native/native.c','-o','native/native.o'],cwd=folder,env=E,check=True,capture_output=True);subprocess.run(['ar','rcs','native/libexample.a','native/native.o'],cwd=folder,env=E,check=True,capture_output=True)
   pkg=folder/'bin/pkg-config';pkg.write_text('#!/bin/sh\ncase "$1" in --libs-only-l) echo -lexample;; --libs-only-L) echo -Lnative;; *) exit 1;; esac\n');pkg.chmod(0o755)
   provider=['--dep-native-pkg','1:example'] if kind=='pkg' else ['--dep-native-command',"1:printf '%s\\n' native/libexample.a; printf '%s\\n' -lm"]
   env={**E,'PATH':str(folder/'bin')+':'+E['PATH']};args=['build','src/main.coil','-o','program','--quiet','--dep-name','1:dep','--dep-package','1:'+str((folder/'dep').resolve()),*provider]
   r=subprocess.run([str(Path(compiler).resolve()),*args],cwd=folder,env=env,capture_output=True,timeout=120);run=subprocess.run([str(folder/'program')],cwd=folder,capture_output=True,timeout=10).returncode if r.returncode==0 else None;rows.append(dict(kind=kind,compiler=label,args=args,exit=r.returncode,run=run,stdout=r.stdout.decode(),stderr=r.stderr.decode()));options.output.write_text(json.dumps(rows,indent=2)+'\n');print(kind,label,r.returncode,run,repr(r.stdout.decode()),repr(r.stderr.decode())[:400],flush=True)

assert len(rows)==4
for row in rows:
 if row['compiler']=='reference':
  assert row['exit']==1 and row['run'] is None and 'native_answer' in row['stderr']
  assert row['stdout']==('native/libexample.a\n' if row['kind']=='sequence' else '-lexample\n')
 else:
  assert row['exit']==0 and row['run']==42 and row['stdout']=='' and row['stderr']==''
