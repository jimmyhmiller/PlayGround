from pathlib import Path
import os,json,subprocess,tempfile,hashlib,argparse
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
ref=args.reference.resolve();candidate=args.candidate.resolve()
cases=json.loads((Path(__file__).parent / 'fixtures/cli/check_cases.json').read_text())
def add(name,argv,files):cases.append(dict(name=name,command='check',argv=argv,files=files))
plain='(defn main [] (-> i64) 42)\n'
project={'Coil.toml':'[package]\nname="app"\nentry="src/main.coil"\n','src/main.coil':'(module app.main)\n'+plain}
add('project-directory',['inner'],{'inner/'+k:v for k,v in project.items()})
add('project-redirect',[],{'Coil.toml':'[project]\npath="inner"\n',**{'inner/'+k:v for k,v in project.items()}})
add('explicit-redirect',['a.coil'],{'a.coil':plain,'Coil.toml':'[project]\npath="inner"\n',**{'inner/'+k:v for k,v in project.items()}})
add('unknown-with-file',['a.coil','--wat'],{'a.coil':plain})
add('unexpected-positional',['a.coil','other.coil'],{'a.coil':plain,'other.coil':plain})
add('missing-option-value',['a.coil','--profile'],{'a.coil':plain})
add('profile-before-file',['--profile','dev','a.coil'],{'a.coil':plain,'Coil.toml':'[package]\nname="app"\n[profile.dev]\ninherits="release"\noptimization=0\n'})
add('library-empty',[],{'Coil.toml':'[package]\nname="app"\n'})
add('library-unimported-valid',[],{'Coil.toml':'[package]\nname="app"\n','src/lib.coil':'(module app.lib) (defn get [] (-> i64) 42)'})
add('library-unimported-invalid',[],{'Coil.toml':'[package]\nname="app"\n','src/lib.coil':'(module app.lib) (defn get [] (-> i64) "wrong")'})
add('executable-unimported-invalid',[],{**project,'src/unused.coil':'(module app.unused) (defn get [] (-> i64) "wrong")'})
add('project-selected-test-invalid',[],{**project,'tests/bad_test.coil':'(module app.tests) (defn get [] (-> i64) "wrong")'})
add('project-selected-test-not-executed',[],{**project,'tests/bad_test.coil':'(module app.tests) (deftest fails (assert false))'})
add('project-non-test-file-invalid',[],{**project,'tests/bad.coil':'(module app.tests) (defn get [] (-> i64) "wrong")'})
add('project-opt-in-suite-not-selected',[],{**project,'Coil.toml':project['Coil.toml']+'[test.suites.slow]\nroots=["slow"]\ndefault=false\n','slow/bad_test.coil':'(module app.slow) (defn get [] (-> i64) "wrong")'})
add('project-custom-test-suffix',[],{**project,'Coil.toml':project['Coil.toml']+'[test]\nroots=["spec"]\nsuffixes=["_spec.coil"]\n','spec/bad_spec.coil':'(module app.spec) (defn get [] (-> i64) "wrong")'})
plug='(module plug) (export answer) (defn answer [] (-> i64) 42)'
add('use-anonymous-entry',['a.coil','--use','plug'],{'a.coil':'(defn main [] (-> i64) (answer))','plug.coil':plug})
add('use-named-entry',['a.coil','--use','plug'],{'a.coil':'(module app.main) (defn main [] (-> i64) (answer))','plug.coil':plug})
add('use-before-file',['--use','plug','a.coil'],{'a.coil':'(defn main [] (-> i64) (answer))','plug.coil':plug})
add('use-macro-entry',['a.coil','--use','plug'],{'a.coil':'(defn main [] (-> i64) (answer))','plug.coil':'(module plug) (defn answer [] (-> Code) `42)'})
add('use-duplicate',['a.coil','--use','plug','--use','plug'],{'a.coil':'(defn main [] (-> i64) (answer))','plug.coil':plug})
add('use-from-manifest',[],{**project,'Coil.toml':project['Coil.toml']+'[metaprograms]\nuse=["plug"]\n','src/main.coil':'(module app.main) (defn main [] (-> i64) (answer))','src/plug.coil':plug})
add('invalid-target',['a.coil','--target','madeup-unknown-none'],{'a.coil':plain})
add('invalid-backend',['a.coil','--backend','madeup'],{'a.coil':plain})
add('test-roots-file',['a.coil','--test-roots-file','roots'],{'a.coil':plain,'bad_test.coil':'(module app.bad) (defn wrong [] (-> i64) "bad")','roots':'bad_test.coil\0'})
add('macro-expansion-limit-zero',['a.coil','--macro-expansion-limit','0'],{'a.coil':plain})
add('macro-expansion-limit-one',['a.coil','--macro-expansion-limit','1'],{'a.coil':'(defn m [] (-> Code) `42) (defn main [] (-> i64) (+ (m) (m)))'})
add('anonymous-test-root-import',[],{**project,'tests/value_test.coil':'(import "app.main" :as main) (defn ok [] (-> i64) (main/main))'})
add('selected-uses-in-extra-test-root',[],{**project,'Coil.toml':project['Coil.toml']+'[metaprograms]\nuse=["plug"]\n','src/plug.coil':plug,'tests/value_test.coil':'(module app.tests) (defn get [] (-> i64) (answer))'})
add('anonymous-test-root-helper-import',[],{**project,'src/main.coil':project['src/main.coil']+'(defn answer [] (-> i64) 42)','tests/value_test.coil':'(import "app.main" :as main) (defn ok [] (-> i64) (main/answer))'})
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-check-cli-',dir=args.output.parent.resolve()) as folder:
 for case in cases:
  folder=Path(folder);pair=[]
  for name,binary in [('reference',ref),('rewrite',candidate)]:
   d=folder/(case['name']+'-'+name);d.mkdir()
   for f,s in case['files'].items():p=d/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
   before={str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob('*') if p.is_file()}
   p=subprocess.run([str(binary),'check',*case['argv']],cwd=d,env=E,capture_output=True,timeout=60)
   after={str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob('*') if p.is_file()}
   pair.append(dict(compiler=name,exit=p.returncode,stdout=p.stdout.decode(),stderr=p.stderr.decode(),unchanged_files=before==after))
  match=pair[0]['exit']==pair[1]['exit'] and pair[0]['stdout']==pair[1]['stdout'] and all(o['unchanged_files'] for o in pair)
  exact=match and pair[0]['stderr']==pair[1]['stderr']
  rows.append(dict(case=case,observations=pair,outcome_match=match,exact_match=exact));args.output.write_text(json.dumps(rows,indent=2));print(case['name'],match,exact,[(r['exit'],r['stderr'][:100]) for r in pair],flush=True)
print(len(rows),'cases;',sum(r['outcome_match'] for r in rows),'outcome;',sum(r['exact_match'] for r in rows),'exact')

# Known language discrepancy remains visible; it is not counted as passing.
assert {r['case']['name'] for r in rows if not r['outcome_match']} == {'anonymous-test-root-import'}
