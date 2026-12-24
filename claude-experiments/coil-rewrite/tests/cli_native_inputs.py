"""Check native ownership, forwarding, C preparation, and dependency activation.
This functional contract is intentionally red until those features are implemented.
No performance claims are derived from this script.
"""
from pathlib import Path
import argparse,json,os,subprocess,tempfile,shutil,hashlib
parser=argparse.ArgumentParser();parser.add_argument("--reference",type=Path,required=True);parser.add_argument("--candidate",type=Path,required=True);parser.add_argument("--output",type=Path,required=True);options=parser.parse_args();options.output.parent.mkdir(parents=True,exist_ok=True)
root=Path.cwd();out=options.output.resolve();env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+env['PATH'])
manifest='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n'
plain='(module app.main) (defn main [] (-> i64) 42)'
foreign='(module app.main) (extern native_answer [] (-> i64)) (defn main [] (-> i64) (native_answer))'
cc='long long native_answer(void) { return 42; }\n'
cases=[]
def add(name,files,argv=None,extra=None,objects=False,modes=None):cases.append(dict(name=name,files=files,argv=argv or ['build','src/main.coil','-o','program','--quiet'],env=extra or {},prepare_objects=objects,modes=modes or {}))
for inherited in [False,True]:
 add('object-'+('inherited' if inherited else 'owned'),{'Coil.toml':manifest+'[link]\nobjects=["native.o"]\n','src/main.coil':foreign,'native.c':cc},extra={'COIL_NAMESPACE_ROOTS':'src'} if inherited else {},objects=True)
add('forwarded-object-not-reapplied',{'Coil.toml':manifest+'[link]\nobjects=["native.o"]\n','src/main.coil':foreign,'native.c':cc},argv=['build','src/main.coil','--runtime-link-flag','native.o','-o','program','--quiet'],extra={'COIL_NAMESPACE_ROOTS':'src'},objects=True)
meta='(module app.meta) (export answer) (defn answer [] (-> Code) (quote 42))'
macro_main='(module app.main) (defn main [] (-> i64) (answer))'
for inherited in [False,True]:
 add('manifest-meta-'+('inherited' if inherited else 'owned'),{'Coil.toml':manifest+'[metaprograms]\nuse=["app.meta"]\n','src/main.coil':macro_main,'src/meta.coil':meta},extra={'COIL_NAMESPACE_ROOTS':'src'} if inherited else {})
add('forwarded-meta-use',{'Coil.toml':manifest+'[metaprograms]\nuse=["app.meta"]\n','src/main.coil':macro_main,'src/meta.coil':meta},argv=['build','src/main.coil','--use','app.meta','-o','program','--quiet'],extra={'COIL_NAMESPACE_ROOTS':'src'})
add('inherited-profile-label',{'Coil.toml':manifest,'src/main.coil':plain},argv=['build','src/main.coil','--profile','parent','-o','program','--quiet'],extra={'COIL_NAMESPACE_ROOTS':'src'})
argc='(module app.main) (defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64) (cast i64 argc))'
for inherited in [False,True]:
 add('run-args-'+('inherited' if inherited else 'owned'),{'Coil.toml':manifest+'[run]\nargs=["one","two"]\n','src/main.coil':argc},argv=['run','src/main.coil'],extra={'COIL_NAMESPACE_ROOTS':'src'} if inherited else {})
for semantic in [False,True]:
 for valid in [False,True]:
  add('cc-'+('valid' if valid else 'invalid')+('-semantic' if semantic else '-native'),{'Coil.toml':manifest+'[cc]\nsources=["native.c"]\n','src/main.coil':foreign if valid else plain,'native.c':cc if valid else 'not valid C { )'},argv=['build','src/main.coil','-o','/dev/null' if semantic else 'program','--quiet'])
# Dependency recipes are executable files so the original's path anchoring of
# flags-command is exercised without relying on a shell-builtin path bug.
for used in [False,True]:
 for missing in [False,True]:
  add('dependency-'+('used' if used else 'unused')+('-bad-provider' if missing else '-provider'),{'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n','src/main.coil':'(module app.main) '+('(import "dep.api" :as dep) (defn main [] (-> i64) (dep/answer))' if used else '(defn main [] (-> i64) 42)'), 'dep/Coil.toml':'[package]\nname="dep"\nsource-roots=["src"]\n[native-dependencies]\nnative={flags-command="flags.sh"}\n','dep/src/lib.coil':'(module dep.api) (export answer) (defn answer [] (-> i64) 42)','dep/flags.sh':'#!/bin/sh\necho visit >> calls\necho '+('-lcoil_missing_selected_dependency' if missing else '-lm')+'\n'},modes={'dep/flags.sh':0o755})
add('unused-dependency-invalid-C',{'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n','src/main.coil':plain,'dep/Coil.toml':'[package]\nname="dep"\n[cc]\nsources=["native.c"]\n','dep/src/lib.coil':'(module dep.api) (export answer) (defn answer [] (-> i64) 42)','dep/native.c':'not valid C { )'})
# Independent expected process/run exits, selected recipe calls and published
# native object counts. A matching failure code alone does not prove that C ran.
expected={
 'object-owned':(0,42,0,0), 'object-inherited':(1,None,0,0),
 'forwarded-object-not-reapplied':(0,42,0,0),
 'manifest-meta-owned':(0,42,0,0), 'manifest-meta-inherited':(1,None,0,0),
 'forwarded-meta-use':(0,42,0,0), 'inherited-profile-label':(0,42,0,0),
 'run-args-owned':(3,None,0,0), 'run-args-inherited':(1,None,0,0),
 'cc-invalid-native':(1,None,0,0), 'cc-valid-native':(0,42,0,1),
 'cc-invalid-semantic':(1,None,0,0), 'cc-valid-semantic':(0,None,0,1),
 'dependency-unused-provider':(0,42,0,0), 'dependency-unused-bad-provider':(0,42,0,0),
 'dependency-used-provider':(0,42,1,0), 'dependency-used-bad-provider':(1,None,1,0),
 'unused-dependency-invalid-C':(1,None,0,0),
}
def conforms(case,value):
 result=(value['exit'],value['run'],len(value['calls'].splitlines()),value['native_object_count'])==expected[case['name']]
 if case['name'] in ['cc-invalid-native','cc-invalid-semantic','unused-dependency-invalid-C']:
  result=result and 'native.c:' in value['stderr']
 return result
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-native-handoff-',dir=out.parent) as temporary:
 for case in cases:
  folder=Path(temporary)/case['name'];pair=[]
  for label,compiler in [('reference',options.reference),('candidate',options.candidate)]:
   if folder.exists():shutil.rmtree(folder)
   folder.mkdir()
   for path,text in case['files'].items():p=folder/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
   for path,mode in case['modes'].items():(folder/path).chmod(mode)
   if case['prepare_objects']:subprocess.run(['clang','-c','native.c','-o','native.o'],cwd=folder,env=env,check=True,capture_output=True)
   result=subprocess.run([str(compiler.resolve()),*case['argv']],cwd=folder,env={**env,**case['env']},capture_output=True,timeout=120)
   run=None
   if result.returncode==0 and (folder/'program').exists():run=subprocess.run([str(folder/'program')],cwd=folder,capture_output=True,timeout=10).returncode
   pair.append(dict(compiler=label,exit=result.returncode,run=run,stdout=result.stdout.decode(),stderr=result.stderr.decode(),calls=(folder/'calls').read_text() if (folder/'calls').exists() else '',native_object_count=len(list((folder/'.coil/build/native').rglob('source.o')))))
  reference_matches=conforms(case,pair[0]);candidate_matches=conforms(case,pair[1]);rows.append(dict(case=case,expected=expected[case['name']],observations=pair,reference_matches=reference_matches,outcome_match=reference_matches and candidate_matches,observable_match=reference_matches and candidate_matches and all(pair[0][k]==pair[1][k] for k in ['stdout','stderr'])));out.write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],reference_matches,candidate_matches,[(v['exit'],v['run'],len(v['calls'].splitlines()),v['native_object_count']) for v in pair],flush=True)

assert all(row["reference_matches"] for row in rows), "reference no longer matches the characterized contract"
assert all(row["outcome_match"] for row in rows), "native input functionality remains incomplete; see raw observations"
