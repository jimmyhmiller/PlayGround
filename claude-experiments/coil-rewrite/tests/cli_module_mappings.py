"""Compare configured namespace lookup and declared source identity with the original."""
from pathlib import Path
import argparse, json, os, subprocess, tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--reference', type=Path, required=True)
parser.add_argument('--candidate', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith('COIL_')}
env.update(COIL_META_CACHE='0', COIL_CT_UNITS='0', COIL_UNITS='')
manifest = '[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n'
body = '(export answer) (defn answer [] (-> i64) 42)'
main = '(module app.main) (import "app.api" :as api) (defn main [] (-> i64) (api/answer))'
cases = []
def add(name, files, exit=0, environment=None, diagnostic=None):
    cases.append(dict(name=name, files=files, exit=exit, environment=environment or {}, diagnostic=diagnostic))
def package(header, source=main, path='private/lib.coil'):
    return {'Coil.toml': manifest+'[modules]\n"app.api"='+json.dumps(path)+'\n', 'src/main.coil': source, path: header+body}
add('headerless', package(''), 1, diagnostic='file has no (module …) declaration')
add('matching-outside-roots', package('(module app.api) '))
add('different-declared-name', package('(module app.real) '))
for explicit in [False, True]:
    for qualifier in ['app.real', 'app.api']:
        source = '(module app.main) (import "app.api"'+(' :as api' if explicit else '')+') (defn main [] (-> i64) ('+qualifier+'/answer))'
        add(('explicit' if explicit else 'default')+'-qualifier-'+qualifier, package('(module app.real) ', source), 0 if qualifier=='app.real' else 1)
add('header-name-not-indexed', package('(module app.real) ', '(module app.main) (import "app.real" :as api) (defn main [] (-> i64) (api/answer))', 'src/lib.coil'), 1)
add('declared-name-loaded-after-alias', package('(module app.real) ', '(module app.main) (import "app.api") (import "app.real" :as api) (defn main [] (-> i64) (api/answer))', 'src/lib.coil'))
add('missing-unused', {'Coil.toml':manifest+'[modules]\n"app.api"="missing.coil"\n', 'src/main.coil':'(module app.main) (defn main [] (-> i64) 42)'}, 1, diagnostic="[modules] namespace 'app.api' points to a file that does not exist")
add('inherited-empty-roots', {'src/main.coil':main, 'private/lib.coil':'(module app.api) '+body}, environment={'COIL_NAMESPACE_ROOTS':'', 'COIL_MODULE_MAP':'app.api=private/lib.coil\n'})
add('inherited-empty-mappings', package('(module app.api) '), 1, environment={'COIL_NAMESPACE_ROOTS':'', 'COIL_MODULE_MAP':''})
add('root-overrides-unfrozen-mappings', package('(module app.api) '), environment={'COIL_MODULE_MAP':'app.api=missing.coil\n'})
add('dependency-module-mapping', {'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n', 'src/main.coil':main.replace('app.api', 'dep.api'), 'dep/Coil.toml':'[package]\nname="dep"\nsource-roots=["src"]\n[modules]\n"dep.api"="private/lib.coil"\n', 'dep/src/empty.coil':'(module dep.empty)', 'dep/private/lib.coil':'(module dep.real) '+body})
add('excluded-file-explicit-mapping', {**package('(module app.api) ',path='src/lib.coil'), 'Coil.toml':manifest+'exclude=["src/lib.coil"]\n[modules]\n"app.api"="src/lib.coil"\n'})
add('multiple-names-one-source', {'Coil.toml':manifest+'[modules]\n"app.api"="private/lib.coil"\n"app.other"="private/lib.coil"\n', 'src/main.coil':'(module app.main) (import "app.api" :as a) (import "app.other" :as b) (defn main [] (-> i64) (+ (a/answer) (b/answer)))', 'private/lib.coil':'(module app.real) (export answer) (defn answer [] (-> i64) 21)'}, 1, diagnostic="source path 'private/lib.coil' is mapped to more than one module")
add('inherited-multiple-names-one-source', {'src/main.coil':'(module app.main) (import "app.api" :as a) (import "app.other" :as b) (defn main [] (-> i64) (+ (a/answer) (b/answer)))', 'private/lib.coil':'(module app.real) (export answer) (defn answer [] (-> i64) 21)'}, environment={'COIL_NAMESPACE_ROOTS':'', 'COIL_MODULE_MAP':'app.api=private/lib.coil\napp.other=private/lib.coil\n'})
add('mapping-in-native-metaprogram', package('(module app.real) ', '(module app.main) (import "app.api" :as api) (defn emit [] (-> Code) (if (= (api/answer) 42) (quote 42) (quote 43))) (defn main [] (-> i64) (emit))'))
add('mapping-through-identity-transform', package('(module app.real) ', '(module app.main) (import "app.api" :as api) (import "coil.phase" :as phase) (defn keep [(program Code)] (-> Code) program) (transform keep :phase (phase/AfterExpand)) (defn main [] (-> i64) (api/answer))'))
for namespace in ['app.api', 'app.real']:
    source='(module app.main) (import "app.api" :as api) (import "coil.primitive" :as p) (defn emit [] (-> Code) `(~(p/syntax->datum (p/code-symbol "'+namespace+'.answer")))) (defn main [] (-> i64) (emit))'
    add('canonical-generated-reference-'+namespace, package('(module app.real) ', source), 0 if namespace=='app.real' else 1)
add('module-after-declaration-prefix', package('(defn unused [] (-> i64) 3) (module app.real) '))
add('first-declared-module-in-multiple-namespace-source', package('(module app.real) ', path='private/lib.coil') | {'private/lib.coil':'(defn unused [] (-> i64) 3) (module app.real) (export answer) (defn answer [] (-> i64) 42) (module app.later) (export answer) (defn answer [] (-> i64) 43)'})
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-module-mappings-',dir=args.output.parent.resolve()) as temporary:
    for case in cases:
        folder=Path(temporary)/case['name'];folder.mkdir()
        for path,text in case['files'].items():
            target=folder/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
        observations=[]
        for label,compiler in [('reference',args.reference),('candidate',args.candidate)]:
            result=subprocess.run([str(compiler.resolve()),'build','src/main.coil','-o','program','--quiet'],cwd=folder,env={**env,**case['environment']},capture_output=True,timeout=120)
            run=None
            if result.returncode==0:
                executed=subprocess.run([str(folder/'program')],cwd=folder,capture_output=True,timeout=10)
                run=dict(exit=executed.returncode,stdout=executed.stdout.decode(),stderr=executed.stderr.decode())
            observations.append(dict(compiler=label,exit=result.returncode,run=run,stdout=result.stdout.decode(),stderr=result.stderr.decode()))
        a,b=observations
        outcome=a['exit']==b['exit']==case['exit'] and a['run']==b['run'] and (a['run'] is None or a['run']['exit']==42)
        if case['diagnostic']:
            outcome=outcome and all(case['diagnostic'] in value['stderr'] for value in observations)
        exact=outcome and all(a[key]==b[key] for key in ['stdout','stderr'])
        rows.append(dict(case=case,observations=observations,outcome_match=outcome,observable_match=exact))
        args.output.write_text(json.dumps(rows,indent=2)+'\n')
        print(case['name'],[(x['exit'],x['run']) for x in observations],outcome,exact,flush=True)
assert all(row['outcome_match'] for row in rows), 'module mapping mismatch; see raw observations'
