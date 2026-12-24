"""Characterize the original build/run/check interface and current rewrite gaps.
This is a functionality inventory, not a scored timing comparison.
"""
from pathlib import Path
import argparse,json,os,stat,subprocess,tempfile,shutil,hashlib
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--name',default='');args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
owned=tempfile.TemporaryDirectory(prefix='coil-build-contract-',dir=args.output.parent.resolve());base=Path(owned.name)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
plain='(defn main [] (-> i64) 42)\n';named='(module app.main)\n'+plain
project={'Coil.toml':'[package]\nname="app"\nentry="src/main.coil"\n','src/main.coil':named}
cases=[]
def add(name,command,argv,files=None,execute=False,run_args=None):cases.append(dict(name=name,command=command,argv=argv,files=files or {},execute=execute,run_args=run_args or []))
for cmd in ['build','run','check']:
 add(cmd+'-help',cmd,['--help']);add(cmd+'-no-input',cmd,[]);add(cmd+'-unknown',cmd,['--wat'])
add('build-plain','build',['a.coil','-o','program'],{'a.coil':plain},True)
add('build-named','build',['a.coil','-o','program'],{'a.coil':named},True)
add('build-entry-namespace-later-only','build',['a.coil','-o','program'],{'a.coil':'(module first) (defn value [] (-> i64) 1) (module later) (defn main [] (-> i64) 42)'},True)
add('build-entry-namespace-inferred-later-only','build',['a.coil','-o','program'],{'a.coil':'(defn value [] (-> i64) 1) (module later) (defn main [] (-> i64) 42)'},True)
add('build-entry-namespace-both','build',['a.coil','-o','program'],{'a.coil':'(module first) (defn main [] (-> i64) 42) (module later) (defn main [] (-> i64) 43)'},True)
add('build-entry-namespace-first-only','build',['a.coil','-o','program'],{'a.coil':'(module first) (defn main [] (-> i64) 42) (module later) (defn value [] (-> i64) 43)'},True)
add('build-entry-namespace-empty-leading-module','build',['a.coil','-o','program'],{'a.coil':'(module first) (module later) (defn main [] (-> i64) 42)'},True)
add('build-default-output','build',['a.coil'],{'a.coil':plain},True)
# Inherited namespace roots are authoritative; direct files own their own tree.
env_source='(module app.main) (import "lib.api" :as lib) (defn main [] (-> i64) (lib/answer))'
env_dep='(module lib.api) (export answer) (defn answer [] (-> i64) 42)'
for name,roots,dependency in [('external','../library','library/unexpected.coil'),('empty','','app/sibling.coil'),('different','../empty','app/sibling.coil'),('repeated','../library:../library/.:../missing','library/unexpected.coil')]:
 add('namespace-env-'+name,'build',['main.coil','-o','program'],{'app/main.coil':env_source,dependency:env_dep,'empty/marker':'exists'},True)
 cases[-1].update(cwd='app',env={'COIL_NAMESPACE_ROOTS':roots})
add('namespace-direct-entry-siblings','build',['app/main.coil','-o','program'],{'app/main.coil':env_source,'app/sibling.coil':env_dep},True)
add('namespace-direct-unrelated-cwd-tree','build',['app/main.coil','-o','program'],{'app/main.coil':env_source,'unrelated/sibling.coil':env_dep},True)
add('namespace-env-missing-root','build',['main.coil','-o','program'],{'main.coil':plain},True)
cases[-1]['env']={'COIL_NAMESPACE_ROOTS':'missing'}
add('namespace-env-file-root','build',['app/main.coil','-o','program'],{'app/main.coil':env_source,'sibling.coil':env_dep},True)
cases[-1]['env']={'COIL_NAMESPACE_ROOTS':'sibling.coil'}
add('build-o0','build',['-O0','a.coil','-o','program'],{'a.coil':plain},True)
add('build-o2','build',['a.coil','-O2','-o','program'],{'a.coil':plain},True)
add('build-project','build',['-o','program'],project,True)
add('build-directory','build',['inner','-o','program'],{'inner/'+k:v for k,v in project.items()},True)
add('build-redirect','build',['-o','program'],{'Coil.toml':'[project]\npath="inner"\n',**{'inner/'+k:v for k,v in project.items()}},True)
add('build-missing','build',['missing.coil','-o','program'])
add('build-invalid-body','build',['a.coil','-o','program'],{'a.coil':'(defn main [] (-> i64) "wrong")\n'})
add('check-plain','check',['a.coil'],{'a.coil':plain})
add('check-project','check',[],project)
add('check-invalid-body','check',['a.coil'],{'a.coil':'(defn main [] (-> i64) "wrong")\n'})
add('check-unused-invalid-body','check',['a.coil'],{'a.coil':plain+'(defn bad [] (-> i64) "wrong")\n'})
add('run-plain','run',['a.coil'],{'a.coil':plain})
add('run-project','run',[],project)
add('run-argv','run',['a.coil','--','one','two'],{'a.coil':'(defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64) (cast i64 argc))\n'})
environment='(extern puts [(ptr i8)] (-> i32)) (defn main [(argc i32) (argv (ptr (ptr i8))) (envp (ptr (ptr i8)))] (-> i64) (puts (load (index envp 0))) (if (= (cast u64 (load (index envp 1))) 0) 42 43))'
add('build-environment-entry','build',['a.coil','-o','program'],{'a.coil':environment},True)
cases[-1]['execution_env']={'PIPELINE_ENV':'sentinel'}
add('build-let-pointer','build',['a.coil','-o','program'],{'a.coil':'(defstruct Box [(value i64)]) (defn update [(box (mut Box))] (-> void) (set! (.value box) 42)) (defn main [] (-> i64) (let [(mut cell) (Box :value 0) p (cast (ptr Box) (mut cell))] (update (mut p)) (.value cell)))'},True)
add('build-match-pointer','build',['a.coil','-o','program'],{'a.coil':'(defstruct Box [(value i64)]) (defn update [(box (mut Box))] (-> void) (set! (.value box) 42)) (defn main [] (-> i64) (let [(mut cell) (Box :value 0) p (cast (ptr Box) (mut cell))] (match (Some p) (Some [q] (update (mut q))) (_ 0)) (.value cell)))'},True)
add('build-match-readonly-value','build',['a.coil','-o','program'],{'a.coil':'(defstruct Box [(value i64)]) (defn update [(box (mut Box))] (-> void) (set! (.value box) 42)) (defn main [] (-> i64) (let [cell (Box :value 0)] (match (Some cell) (Some [q] (update (mut q))) (_ 0)) 0))'},False)
add('build-canonical-datum-call','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/syntax->datum (p/code-symbol "lib.answer$test")))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-datum-address','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(p/call-ptr (p/fnptr-of ~(p/syntax->datum (p/code-symbol "lib.answer$test"))))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-datum-does-not-capture','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/code-symbol "lib.answer$test"))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'})
add('build-canonical-derived-caller','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [(prototype Code)] (-> Code) `(~(p/datum->syntax prototype "lib.answer$test"))) (defn main [] (-> i64) (emit ignored))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-derived-introduced','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [(prototype Code)] (-> Code) `(~(p/datum->syntax `anchor "lib.answer$test"))) (defn main [] (-> i64) (emit ignored))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-quoted','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~`lib.answer$test)) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-fresh','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/fresh-identifier "lib.answer$test"))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},False)
add('build-canonical-fresh-prototype','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/datum->syntax (p/fresh-identifier "anchor") "lib.answer$test"))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},False)
add('build-canonical-data-prototype','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/datum->syntax (p/code-symbol "anchor") "lib.answer$test"))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},False)
add('build-canonical-stripped-fresh','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/datum->syntax (p/syntax->datum (p/fresh-identifier "anchor")) "lib.answer$test"))) (defn main [] (-> i64) (emit))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'},True)
add('build-canonical-authored-through-transform','build',['a.coil','-o','program'],{'a.coil':'(module app) (import "lib") (import "coil.phase" :as phase) (defn keep [(program Code)] (-> Code) program) (transform keep :phase (phase/AfterExpand)) (defn main [] (-> i64) (lib.answer$test))\n','lib.coil':'(module lib) (defn answer$test [] (-> i64) 42)\n'})
add('check-library-no-main','check',['a.coil'],{'a.coil':'(defn library [] (-> i64) 42)\n'})
raw='(defprimitive raw :llvm-ir)\n(defn unused [] (-> i64) (raw i64 [] "ret i64 %missing"))\n'+plain
add('check-unused-invalid-llvm','check',['a.coil'],{'a.coil':raw})
add('build-unused-invalid-llvm','build',['a.coil','-o','program'],{'a.coil':raw})
add('check-unused-generic-valid','check',['a.coil'],{'a.coil':plain+'(defn generic [T] [(x T)] (-> T) x)\n'})
add('check-unused-generic-invalid','check',['a.coil'],{'a.coil':plain+'(defn generic [T] [(x T)] (-> i64) "wrong")\n'})

add('build-quiet','build',['a.coil','-o','program','--quiet'],{'a.coil':plain},True)
add('build-default-project','build',[],project,True)
add('build-default-directory','build',['inner'],{'inner/'+k:v for k,v in project.items()},True)
add('build-manifest-output','build',[],{**project,'Coil.toml':project['Coil.toml']+'[build]\nout="dist/output"\n'},True)
add('build-explicit-overrides-manifest-output','build',['src/main.coil'],{**project,'Coil.toml':project['Coil.toml']+'[build]\nout="dist/output"\n'},True)
add('build-missing-output-parent','build',['a.coil','-o','missing/program'],{'a.coil':plain})
add('build-literal-output','build',['a.coil','-o',"program ' ; $literal"],{'a.coil':plain},True)
add('build-null','build',['a.coil','-o','/dev/null'],{'a.coil':plain})
add('build-null-library','build',['a.coil','-o','/dev/null'],{'a.coil':'(defn answer [] (-> i64) 42)'})
add('build-link-flags','build',['a.coil','-o','program','--link-flag','-Wl,-rpath,@loader_path/a folder'],{'a.coil':plain},True)
argc='(defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64) (cast i64 argc))'
add('run-manifest-arguments','run',[],{**project,'src/main.coil':'(module app.main) '+argc,'Coil.toml':project['Coil.toml']+'[run]\nargs=["one","two"]\n'})
add('run-manifest-arguments-overridden','run',['--','replacement'],{**project,'src/main.coil':'(module app.main) '+argc,'Coil.toml':project['Coil.toml']+'[run]\nargs=["one","two"]\n'})
add('run-empty-arguments-override','run',['--'],{**project,'src/main.coil':'(module app.main) '+argc,'Coil.toml':project['Coil.toml']+'[run]\nargs=["one","two"]\n'})
add('run-literal-arguments','run',['a.coil','--',"a ' ; $literal",''],{'a.coil':'(extern puts [(ptr i8)] (-> i32)) (defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64) (puts (load (index argv 1))) (cast i64 argc))'})
cwd='(extern getcwd [(ptr i8) u64] (-> (ptr i8))) (extern puts [(ptr i8)] (-> i32)) (defn main [] (-> i64) (puts (getcwd (cast (ptr i8) 0) 0)) 0)'
add('run-project-directory-cwd','run',['inner'],{'inner/'+k:(cwd if k=='src/main.coil' else v) for k,v in project.items()})
add('run-in-directory','run',['a.coil','--run-in','child'],{'a.coil':cwd,'child/marker':'exists'})
add('run-signal','run',['a.coil'],{'a.coil':'(extern raise [i32] (-> i32)) (defn main [] (-> i64) (raise 15) 0)'})

add('build-invalid-preserves-existing-output','build',['a.coil','-o','program'],{'a.coil':'(defn main [] (-> i64) "wrong")','program':'previous output'})
add('build-link-failure-preserves-existing-output','build',['a.coil','-o','program','--link-flag','-lcoil_missing_cli_test_library'],{'a.coil':plain,'program':'previous output'})

for probe in json.loads((Path(__file__).parent / 'fixtures/cli/namespace_cases.json').read_text()):
 add('namespace-'+probe['name'],'check' if probe['name']=='entry-import-duplicate' else 'build',[],probe['files'],probe['name']!='entry-import-duplicate')

for probe in json.loads((Path(__file__).parent / 'fixtures/cli/language_cases.json').read_text()):
 add('language-'+probe['name'],'build',['a.coil','-o','program','--quiet'],probe['files'],True)
 cases[-1]['env']=probe['env']
cases=[case for case in cases if args.name in case['name']]
assert cases,'no matching cases'
rows=[]
for case in cases:
 folder=base/case['name'];pair=[]
 for label,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
  if folder.exists():shutil.rmtree(folder)
  folder.mkdir()
  for name,text in case['files'].items():f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(text.encode())
  before={str(f.relative_to(folder)):hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob('*') if f.is_file()}
  working=folder/case.get('cwd','.')
  environment={**E,**case.get('env',{})}
  r=subprocess.run([str(binary),case['command'],*case['argv']],cwd=working,env=environment,capture_output=True,timeout=60)
  outputs=[]
  for f in sorted(folder.rglob('*')):
   if f.is_file() and str(f.relative_to(folder)) not in before:
    item=dict(path=str(f.relative_to(folder)),mode=stat.S_IMODE(f.stat().st_mode),size=f.stat().st_size)
    if case['execute'] and os.access(f,os.X_OK) and f.read_bytes()[:4] in [b'\xcf\xfa\xed\xfe',b'\xce\xfa\xed\xfe',b'\x7fELF']:
     result=subprocess.run([str(f),*case['run_args']],cwd=working,env=case.get('execution_env',environment),capture_output=True,timeout=20);item['execution']=dict(exit=result.returncode,stdout=result.stdout.decode(),stderr=result.stderr.decode())
    outputs.append(item)
  pair.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),outputs=outputs,changed_inputs=[name for name,digest in before.items() if not (folder/name).exists() or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest]))
 # Generated code bytes/size need not match. Compare observable behavior and paths.
 normalized=[{k:([{kk:vv for kk,vv in item.items() if kk!='size'} for item in v] if k=='outputs' else v) for k,v in o.items() if k!='compiler'} for o in pair]
 outcomes=[{k:v for k,v in row.items() if k!='stderr'} for row in normalized]
 rows.append(dict(case=case,observations=pair,outcome_match=outcomes[0]==outcomes[1],observable_match=normalized[0]==normalized[1]));args.output.write_text(json.dumps(rows,indent=2));print(case['name'],pair[0]['exit'],pair[1]['exit'],rows[-1]['observable_match'],flush=True)
print(len(rows),'characterized; matches',sum(r['observable_match'] for r in rows))

assert all(r['outcome_match'] for r in rows), [r['case']['name'] for r in rows if not r['outcome_match']]
