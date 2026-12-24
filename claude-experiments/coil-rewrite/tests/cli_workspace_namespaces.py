"""Compare workspace namespace admission, including mapped and opaque sources."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile

parser=argparse.ArgumentParser()
parser.add_argument('--reference',type=Path,required=True)
parser.add_argument('--candidate',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
args.output.parent.mkdir(parents=True,exist_ok=True)
environment={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
environment.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
workspace='[workspace]\nname="ws"\nmembers=["app"]\n'
member='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n'
plain='(defn main [] (-> i64) 42)'
def package(module='ws.app.main'):
    return {'Coil.toml':workspace,'app/Coil.toml':member,'app/src/main.coil':'(module '+module+') '+plain}
cases=[]
def add(name,files,exit=0,env=None,cwd='app',argv=None,diagnostic='boundary'):
    cases.append(dict(name=name,files=files,expected=exit,env=env or {},cwd=cwd,argv=argv or ['build','-o','program','--quiet'],diagnostic=diagnostic))
for name,module in [('valid','ws.app.main'),('wrong','app.main'),('exact-prefix','ws.app'),('empty-segment','ws.app.'),('shared-prefix','ws.apple.main')]:
    add(name,package(module),0 if name=='valid' else 1)
add('unused-wrong',{**package(),'app/src/unused.coil':'(module wrong) (defn unused [] (-> i64) 1)'},1)
add('excluded-wrong',{**package(),'app/Coil.toml':member+'exclude=["src/unused.coil"]\n','app/src/unused.coil':'(module wrong)'})
add('unnamed-unused',{**package(),'app/src/unused.coil':'(defn unused [] (-> i64) 1)'})
add('second-module-wrong',{**package(),'app/src/main.coil':'(module ws.app.main) '+plain+' (module wrong) (defn unused [] (-> i64) 1)'})
for location in ['src','private']:
    for key,declared in [('ws.app.api','wrong'),('wrong','ws.app.api')]:
        source='(module ws.app.main) (import "'+key+'" :as api) (defn main [] (-> i64) (api/answer))'
        add('mapping-'+location+'-'+key,{**package(),'app/Coil.toml':member+'[modules]\n"'+key+'"="'+location+'/lib.coil"\n','app/src/main.coil':source,'app/'+location+'/lib.coil':'(module '+declared+') (export answer) (defn answer [] (-> i64) 42)'},0 if key=='ws.app.api' else 1)
add('excluded-mapping',{**package(),'app/Coil.toml':member+'exclude=["src/lib.coil"]\n[modules]\n"wrong"="src/lib.coil"\n','app/src/main.coil':'(module ws.app.main) (import "wrong" :as api) (defn main [] (-> i64) (api/answer))','app/src/lib.coil':'(module ws.app.api) (export answer) (defn answer [] (-> i64) 42)'})
add('project-handoff-replaces-inherited-mappings',{**package(),'app/src/main.coil':'(module ws.app.main) (import "wrong" :as api) (defn main [] (-> i64) (api/answer))','app/private/lib.coil':'(module ws.app.api) (export answer) (defn answer [] (-> i64) 42)'},exit=1,env={'COIL_NAMESPACE_ROOTS':'src','COIL_MODULE_MAP':'wrong=private/lib.coil\n','COIL_WORKSPACE_PACKAGES':'ws.app=${CASE}/app\n'},diagnostic='namespace')
add('explicit-file-keeps-inherited-mapping-outside-roots',{**package(),'app/src/main.coil':'(module ws.app.main) (import "wrong" :as api) (defn main [] (-> i64) (api/answer))','app/private/lib.coil':'(module ws.app.api) (export answer) (defn answer [] (-> i64) 42)'},env={'COIL_NAMESPACE_ROOTS':'src','COIL_MODULE_MAP':'wrong=private/lib.coil\n','COIL_WORKSPACE_PACKAGES':'ws.app=${CASE}/app\n'},argv=['build','src/main.coil','-o','program','--quiet'])
add('project-handoff-applies-local-mapping-outside-roots',{**package(),'app/Coil.toml':member+'[modules]\n"wrong"="private/lib.coil"\n','app/src/main.coil':'(module ws.app.main) (import "wrong" :as api) (defn main [] (-> i64) (api/answer))','app/private/lib.coil':'(module ws.app.api) (export answer) (defn answer [] (-> i64) 42)'},env={'COIL_NAMESPACE_ROOTS':'src','COIL_MODULE_MAP':'','COIL_WORKSPACE_PACKAGES':'ws.app=${CASE}/app\n'})
for name,description,module,exit in [
    ('inherited-valid','alpha=${CASE}/src\n','alpha.main',0),
    ('inherited-wrong','alpha=${CASE}/src\n','wrong.main',1),
    ('overlap-last-inner','outer=${CASE}\ninner=${CASE}/src\n','inner.main',0),
    ('overlap-last-outer','inner=${CASE}/src\nouter=${CASE}\n','inner.main',1),
    ('marker','alpha!alpha.fold=${CASE}/src\n','alpha.main',0),
    ('marker-wrong','alpha!alpha.fold=${CASE}/src\n','wrong.main',1),
    ('empty-metadata','','wrong.main',0),
    ('malformed-metadata','ignored line\nempty=\n','wrong.main',0),
    ('trailing-directory-slash','alpha=${CASE}/src/\n','wrong.main',0),
]:
    add(name,{'src/main.coil':'(module '+module+') '+plain},exit,{'COIL_NAMESPACE_ROOTS':'src','COIL_WORKSPACE_PACKAGES':description},'.',['build','src/main.coil','-o','program','--quiet'])
add('directory-segment-boundary',{'src-other/main.coil':'(module wrong.main) '+plain},env={'COIL_NAMESPACE_ROOTS':'src-other','COIL_WORKSPACE_PACKAGES':'alpha=${CASE}/src\n'},cwd='.',argv=['build','src-other/main.coil','-o','program','--quiet'])
for valid in [False,True]:
    add('sibling-'+('valid' if valid else 'wrong'),{**package(),'Coil.toml':'[workspace]\nname="ws"\nmembers=["app","other"]\n','other/Coil.toml':'[package]\nname="other"\n','other/unused.coil':'(module '+('ws.other.api' if valid else 'wrong')+')'},0 if valid else 1)
reader='(module ws.app.reader) (reader-provider "ws.app.reader" read-source) (defn read-source [(context Code)] (-> Code) (quote 42))'
for name,marker,exit in [('guest-valid','// coil-module: ws.app.data\n',0),('guest-wrong','// coil-module: wrong\n',1),('guest-unmarked','opaque first line\n',0)]:
    add(name,{**package(),'app/Coil.toml':member+'[readers]\n".guest"="ws.app.reader"\n','app/src/reader.coil':reader,'app/src/data.guest':marker+'{ [ )'},exit)
add('guest-mapping-overrides-marker',{**package(),'app/Coil.toml':member+'[readers]\n".guest"="ws.app.reader"\n[modules]\n"ws.app.data"="src/data.guest"\n','app/src/reader.coil':reader,'app/src/data.guest':'// coil-module: wrong\n{ [ )'})
for command in ['check','run']:
    for valid in [False,True]:
        add(command+'-'+('valid' if valid else 'wrong'),package('ws.app.main' if valid else 'wrong.main'),(42 if command=='run' else 0) if valid else 1,argv=[command])
for valid in [False,True]:
    add('test-file-'+('valid' if valid else 'wrong'),{**package(),'app/tests/a_test.coil':'(module '+('ws.app.tests' if valid else 'wrong')+') (deftest alpha (assert true))'},0 if valid else 1,argv=['test','tests/a_test.coil','--list'])
add('help-does-not-index-namespaces',package('wrong.main'),argv=['build','--help'])
rows=[]
def source_hashes(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='program'}
with tempfile.TemporaryDirectory(prefix='coil-workspace-names-',dir=args.output.parent.resolve()) as temporary:
    for case in cases:
        folder=Path(temporary)/case['name'];folder.mkdir()
        for path,text in case['files'].items():
            target=folder/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
        before=source_hashes(folder)
        extra={k:v.replace('${CASE}',str(folder)) for k,v in case['env'].items()}
        observations=[]
        for label,compiler in [('reference',args.reference),('candidate',args.candidate)]:
            result=subprocess.run([str(compiler.resolve()),*case['argv']],cwd=folder/case['cwd'],env={**environment,**extra},capture_output=True,timeout=120)
            run=None
            if case['argv'][0]=='build' and result.returncode==0 and '--help' not in case['argv']:
                executed=subprocess.run([str(folder/case['cwd']/'program')],capture_output=True,timeout=10)
                run=dict(exit=executed.returncode,stdout=executed.stdout.decode(),stderr=executed.stderr.decode())
            observations.append(dict(compiler=label,exit=result.returncode,stdout=result.stdout.decode(),stderr=result.stderr.decode(),run=run,changed_inputs=[p for p,sha in before.items() if not (folder/p).is_file() or hashlib.sha256((folder/p).read_bytes()).hexdigest()!=sha]))
        a,b=observations
        outcome=a['exit']==b['exit']==case['expected'] and a['run']==b['run'] and not a['changed_inputs'] and not b['changed_inputs'] and (a['run'] is None or a['run']['exit']==42)
        if case['expected']==1:
            outcome=outcome and all(('must be named' if case['diagnostic']=='boundary' else 'namespace') in x['stderr'] for x in observations)
        exact=outcome and all(a[k]==b[k] for k in ['stdout','stderr'])
        rows.append(dict(case=case,observations=observations,outcome_match=outcome,observable_match=exact))
        args.output.write_text(json.dumps(rows,indent=2)+'\n')
        print(case['name'],a['exit'],b['exit'],outcome,exact,flush=True)
assert all(x['outcome_match'] for x in rows),'workspace namespace mismatch; see raw observations'
