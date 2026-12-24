"""Eager dependency C preparation and lazy linking through public wrappers."""
from pathlib import Path
import argparse,subprocess,os,json,tempfile,shutil,shlex
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);o=p.parse_args();o.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH']);clang=shutil.which('clang',path=E['PATH']);assert clang
root='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src","tests"]\n[dependencies]\ndep={path="dep"}\n';dep='[package]\nname="dep"\nsource-roots=["src"]\n[cc]\nsources=["native.c"]\n';plain='(module app.main) (defn main [] (-> i64) 42)';used='(module app.main) (import "dep.api" :as dep) (defn main [] (-> i64) (dep/answer))';api='(module dep.api) (extern native_answer [] (-> i64)) (export answer) (defn answer [] (-> i64) (native_answer))';test='(module app.tests) (import "dep.api" :as dep) (deftest native-answer (assert-eq (dep/answer) 42))';cc='long long native_answer(void) { return 42; }\n'
cases=[('used-build',['build','src/main.coil','-o','program','--quiet'],used,0,42,1),('unused-C-with-conflicting-main',['build','src/main.coil','-o','program','--quiet'],plain,0,42,1),('used-run',['run','src/main.coil'],used,42,None,1),('used-file-test',['test','tests/a_test.coil'],used,0,None,1),('used-project-test',['test'],used,0,None,1),('unused-invalid-semantic',['build','src/main.coil','-o','/dev/null','--quiet'],plain,1,None,0),('authored-and-compiled-objects',['build','src/main.coil','-o','program','--quiet'],used,0,42,1),('inherited-parent-C-child-provider',['build','-o','program','--quiet'],used,0,42,1)]
rows=[]
with tempfile.TemporaryDirectory(prefix='dependency-C-',dir=o.output.parent.resolve()) as temp:
 for name,args,main,expected_exit,expected_run,objects in cases:
  folder=Path(temp)/name;pair=[]
  for label,binary in [('reference',o.reference.resolve()),('candidate',o.candidate.resolve())]:
   if folder.exists():shutil.rmtree(folder)
   for d in ['src','tests','dep/src','bin']:(folder/d).mkdir(parents=True,exist_ok=True)
   (folder/'Coil.toml').write_text(root);(folder/'src/main.coil').write_text(main);(folder/'tests/a_test.coil').write_text(test);(folder/'dep/src/lib.coil').write_text(api);config=dep;text=cc;env=E
   if name=='unused-C-with-conflicting-main':text+='int main(void) { return 7; }\n'
   if name=='unused-invalid-semantic':text='not valid C { )'
   if name=='authored-and-compiled-objects':
    config+='[link]\nobjects=["other.o"]\n';(folder/'dep/other.c').write_text('long long other_answer(void) { return 40; }\n');subprocess.run([clang,'-c','dep/other.c','-o','dep/other.o'],cwd=folder,env=E,capture_output=True,check=True);text='long long other_answer(void); long long native_answer(void) { return other_answer()+2; }\n'
   if name=='inherited-parent-C-child-provider':
    config+='[native-dependencies]\nnative={flags-command="flags.sh"}\n';script=folder/'dep/flags.sh';script.write_text('#!/bin/sh\necho "FLAGS:${COIL_PACKAGE_NAME-unset}" >> events\necho -lm\n');script.chmod(0o755)
    wrapper=folder/'bin/clang';wrapper.write_text('#!/bin/sh\nfor arg do case "$arg" in */dep/native.c|dep/native.c) echo "CC:${COIL_PACKAGE_NAME-unset}" >> events;; esac; done\nexec '+shlex.quote(clang)+' "$@"\n');wrapper.chmod(0o755);env={**E,'PATH':str(folder/'bin')+':'+E['PATH'],'COIL_NAMESPACE_ROOTS':'src:tests','COIL_PACKAGE_NAME':'parent'}
   (folder/'dep/Coil.toml').write_text(config);(folder/'dep/native.c').write_text(text)
   r=subprocess.run([str(binary),*args],cwd=folder,env=env,capture_output=True,timeout=120);run=subprocess.run([str(folder/'program')],cwd=folder,env=env,capture_output=True,timeout=10).returncode if r.returncode==0 and (folder/'program').exists() else None;value=dict(compiler=label,exit=r.returncode,run=run,stdout=r.stdout.decode(),stderr=r.stderr.decode(),objects=len(list((folder/'.coil/build/native').rglob('source.o'))),events=(folder/'events').read_text() if (folder/'events').exists() else '');value['conforms']=(value['exit'],value['run'],value['objects'])==(expected_exit,expected_run,objects)
   if name=='unused-invalid-semantic':value['conforms']=value['conforms'] and 'native.c:' in value['stderr']
   if name=='inherited-parent-C-child-provider':value['conforms']=value['conforms'] and value['events']=='CC:parent\nFLAGS:app\n'
   pair.append(value)
  row=dict(name=name,args=args,observations=pair,outcome_match=all(v['conforms'] for v in pair));rows.append(row);o.output.write_text(json.dumps(rows,indent=2)+'\n');print(name,[(v['exit'],v['run'],v['objects'],v['events'],v['conforms']) for v in pair],flush=True)
assert all(r['observations'][0]['conforms'] for r in rows),'reference native C contract differs'
assert all(r['outcome_match'] for r in rows),'dependency C behavior differs'
