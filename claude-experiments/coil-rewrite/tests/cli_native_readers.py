"""Native reader admission through --use and manifest suffix/module mappings."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='')
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
raw='foreign [ { syntax'
provider='(module rd) (import "coil.primitive" :as p) (reader-provider "rd" read-source) '
generate='(defn read-source [(context Code)] (-> Code) (if (and (p/code-eq (p/code-nth context 2) `"foreign [ { syntax") (p/code-eq (p/code-nth context 3) `entry)) `(do (module generated) (defn* ~(p/datum->syntax context "main") [] (-> i64) 42)) (p/error "wrong reader context")))'
cases=[]
def add(name,files,argv,exit=0,stdout='',stderr='',program=None,env=None):cases.append(dict(name=name,files=files,argv=argv,exit=exit,stdout=stdout,stderr=stderr,program=program,env=env or {}))
for command in ['run','check','build']:
 argv=[command,'input.raw','--use','rd']+(['-o','program','--quiet'] if command=='build' else [])
 add(command+'-use-raw',{'input.raw':raw,'rd.coil':provider+generate},argv,exit=42 if command=='run' else 0,program=42 if command=='build' else None,env={'COIL_NAMESPACE_ROOTS':'.'})
add('provider-wrapper-module',{'input.raw':raw,'rd.coil':'(module rd) (reader-provider "rd.impl" read-source)','impl.coil':provider.replace('(module rd)','(module rd.impl)').replace('(reader-provider "rd" read-source)','')+generate},['run','input.raw','--use','rd'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
for command in ['run','check']:
 add(command+'-reader-error',{'input.raw':raw,'rd.coil':provider+'(defn read-source [(context Code)] (-> Code) (p/error "reader stopped"))'},[command,'input.raw','--use','rd'],exit=1,stderr='error: reader stopped\n',env={'COIL_NAMESPACE_ROOTS':'.'})
add('ambiguous-providers',{'input.raw':raw,'rd.coil':provider+generate,'second.coil':provider.replace('(module rd)','(module second)').replace('(reader-provider "rd"','(reader-provider "second"')+generate},['check','input.raw','--use','rd','--use','second'],exit=1,stderr='error: reader-provider: more than one --use module declares a reader provider\n',env={'COIL_NAMESPACE_ROOTS':'.'})
add('duplicate-identical-provider-definitions',{'input.raw':raw,'rd.coil':provider+generate,'wrapper.coil':'(module wrapper) (reader-provider "rd" read-source)'},['run','input.raw','--use','rd','--use','wrapper'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
add('ordinary-code-delegated-to-explicit-reader',{'input.coil':'(module old) (defn main [] (-> i64) 77)','rd.coil':provider+'(defn read-source [(context Code)] (-> Code) `(do (module generated) (defn* ~(p/datum->syntax context "main") [] (-> i64) 42)))'},['run','input.coil','--use','rd'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
manifest='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n[readers]\n".guest"="rd"\n[modules]\n"app.data"="src/data.guest"\n'
reader=provider+'(defn read-source [(context Code)] (-> Code) (if (p/code-eq (p/code-nth context 2) `"value=42") (p/code-read "(const answer 42)" `(reader-config)) (p/error "unused reader input evaluated")))'
files={'Coil.toml':manifest,'src/main.coil':'(module app.main) (import "app.data" :as d) (defn main [] (-> i64) d/answer)','src/rd.coil':reader,'src/data.guest':'value=42','src/unused.guest':'do not evaluate'}
for command in ['run','check','build']:
 add(command+'-manifest-mapped-import',files,[command]+(['-o','program','--quiet'] if command=='build' else []),exit=42 if command=='run' else 0,program=42 if command=='build' else None)
# Reader setup is retained; each read owns a fresh executable scope.
state_reader=provider+'(defn read-source [(context Code)] (-> Code) (let [calls (p/alloc-static i64)] (store! calls (+ (load calls) 1)) `(do (const ~(p/datum->syntax context "answer") ~(load calls)))))'
add('one-provider-two-imports',{'Coil.toml':manifest+'"app.more"="src/more.guest"\n','src/main.coil':'(module app.main) (import "app.data" :as d) (import "app.more" :as m) (defn main [] (-> i64) (+ d/answer m/answer))','src/rd.coil':state_reader,'src/data.guest':'one','src/more.guest':'two'},['run'],exit=2)
args_reader=provider+'(defn read-source [(context Code)] (-> Code) (if (and (= (p/code-count (p/code-nth context 5)) 3) (p/code-eq (p/code-nth (p/code-nth context 5) 1) `"alpha") (p/code-eq (p/code-nth (p/code-nth context 5) 2) `"--beta")) `(do (module generated) (defn* ~(p/datum->syntax context "main") [] (-> i64) 42)) (p/error "wrong reader args")))'
add('native-reader-arguments',{'input.raw':raw,'rd.coil':args_reader},['run','input.raw','--use','rd','--','alpha','--beta'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
batch_reader=provider+'(defn read-source [(context Code)] (-> Code) (if (and (= (p/code-count (p/code-nth context 4)) 3) (p/code-eq (p/code-nth (p/code-nth (p/code-nth context 4) 2) 1) `"second.raw") (p/code-eq (p/code-nth (p/code-nth (p/code-nth context 4) 2) 2) `"two")) `(do (module generated) (defn* ~(p/datum->syntax context "main") [] (-> i64) 42)) (p/error "wrong reader batch")))'
add('native-two-input-batch',{'input.raw':raw,'second.raw':'two','rd.coil':batch_reader},['run','input.raw','second.raw','--use','rd'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
add('native-missing-second-input',{'input.raw':raw,'rd.coil':provider+generate},['check','input.raw','missing.raw','--use','rd'],exit=1,stderr="error: no such file: 'missing.raw'\n",env={'COIL_NAMESPACE_ROOTS':'.'})
for command in ['run','check','build']:
 ctx_reader=provider+'(defn read-source [(context Code)] (-> Code) (if (and (p/code-eq (p/code-nth context 3) `import) (p/code-eq (p/code-nth (p/code-nth (p/code-nth context 4) 1) 1) `"src/main.coil")) (p/code-read "(const answer 42)" `(reader-config)) (p/error "wrong project reader batch")))'
 add(command+'-project-reader-batch',{**files,'src/rd.coil':ctx_reader},[command]+(['-o','program','--quiet'] if command=='build' else []),exit=42 if command=='run' else 0,program=42 if command=='build' else None)
add('import-reader-error-context',{**files,'src/rd.coil':provider+'(defn read-source [(context Code)] (-> Code) (p/error "reader stopped"))'},['check'],exit=1,stderr="error: reading '<case>/src/data.guest' with reader 'rd': reader stopped\n")
private_reader=provider+'(defn step [] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell))) (defn read-source [(context Code)] (-> Code) (step) `(do (const ~(p/datum->syntax context "answer") ~(step))))'
add('private-functions-have-invocation-lifetimes',{'Coil.toml':manifest+'"app.more"="src/more.guest"\n','src/main.coil':'(module app.main) (import "app.data" :as d) (import "app.more" :as m) (defn main [] (-> i64) (+ d/answer m/answer))','src/rd.coil':private_reader,'src/data.guest':'one','src/more.guest':'two'},['run'],exit=4)
# The wrapper does not import its implementation into the consumer graph.
# Free aliases and type conventions in returned Code retain definition context.
hygiene_base={'input.raw':raw,'rd.coil':'(module rd) (reader-provider "rd.impl" read-source)'}
for name,imports,body,answer in [
 ('definition-import-alias','(import "values" :as value)','(value/answer)',42),
 ('definition-primitive-array','(import "coil.primitive" :as primitive)','(let [tape (primitive/alloc-stack (array u8 30000))] 42)',42),
 ('definition-calling-convention','(import "coil.cc" :as cc)','(~(p/datum->syntax context "abs") -42)',42)]:
 extra='(extern '+ '~(p/datum->syntax context "abs")'+' :cc (cc/C) [i32] (-> i32))' if name=='definition-calling-convention' else ('(import "values" :as consumer-value)' if name=='definition-import-alias' else '(import "coil.primitive" :as consumer-primitive)')
 impl='(module rd.impl) (import "coil.primitive" :as p) '+imports+' (defn read-source [(context Code)] (-> Code) `(do (module generated) '+extra+' (defn* ~(p/datum->syntax context "main") [] (-> i64) '+('(cast i64 '+body+')' if name=='definition-calling-convention' else body)+')))'
 add(name,{**hygiene_base,'impl.coil':impl,'values.coil':'(module values) (export answer) (defn answer [] (-> i64) 42)'},['run','input.raw','--use','rd'],exit=answer,env={'COIL_NAMESPACE_ROOTS':'.'})
collision_impl='(module rd.impl) (import "coil.primitive" :as p) (import "values" :as value) (defn read-source [(context Code)] (-> Code) `(do (module generated) (import "values" :as consumer-value) (import "other" :as value) (defn* ~(p/datum->syntax context "main") [] (-> i64) (value/answer))))'
add('reader-definition-alias-resists-consumer-capture',{**hygiene_base,'impl.coil':collision_impl,'values.coil':'(module values) (export answer) (defn answer [] (-> i64) 42)','other.coil':'(module other) (export answer) (defn answer [] (-> i64) 7)'},['run','input.raw','--use','rd'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
add('reader-definition-later-explicitly-imported',{**hygiene_base,'impl.coil':collision_impl.replace('(import "other" :as value)','(import "rd.impl" :as implementation)'),'values.coil':'(module values) (export answer) (defn answer [] (-> i64) 42)'},['run','input.raw','--use','rd'],exit=42,env={'COIL_NAMESPACE_ROOTS':'.'})
for name,body,answer,stdout in [
 ('reader-constant-effects','(extern puts [(ptr i8)] (-> i32)) (defn compute [] (-> i64) (puts c"constant") 7) (const value (compute)) (defn read-source [(context Code)] (-> Code) `(do (const ~(p/datum->syntax context "answer") ~value)))',14,'constant\n'*3),
 ('reader-constant-static-lifetime','(defn compute [] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell))) (const value (compute)) (defn read-source [(context Code)] (-> Code) `(do (const ~(p/datum->syntax context "answer") ~value)))',2,'')]:
 add(name,{'Coil.toml':manifest+'"app.more"="src/more.guest"\n','src/main.coil':'(module app.main) (import "app.data" :as d) (import "app.more" :as m) (defn main [] (-> i64) (+ d/answer m/answer))','src/rd.coil':provider+body,'src/data.guest':'one','src/more.guest':'two'},['run'],exit=answer,stdout=stdout)
rows=[]
with tempfile.TemporaryDirectory(prefix='native-readers-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and c['name']!=a.name:continue
  row=dict(case=c['name']);folder=Path(temp)/c['name'];folder.mkdir()
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   # Each compiler starts with exactly the same authored files and no outputs.
   for name,text in c['files'].items():
    f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(text)
   program=folder/'program'
   if program.exists():program.unlink()
   r=subprocess.run([str(binary.resolve()),*c['argv']],cwd=folder,env={**E,**c['env']},capture_output=True,text=True,timeout=120)
   row[label]=dict(exit=r.returncode,stdout=r.stdout.replace(str(folder),'<case>'),stderr=r.stderr.replace(str(folder),'<case>'))
   if c['program'] is not None and program.exists():
    v=subprocess.run([str(program)],cwd=folder,env=E,capture_output=True,text=True,timeout=20);row[label]['program']=dict(exit=v.returncode,stdout=v.stdout,stderr=v.stderr)
  expected=dict(exit=c['exit'],stdout=c['stdout'],stderr=c['stderr'])
  if c['program'] is not None:expected['program']=dict(exit=c['program'],stdout='',stderr='')
  row['exact']=row['candidate']==row['reference'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row,flush=True)
  assert row['reference']==expected,('original contract',c['name'],expected,row)
  if not a.observe:assert row['candidate']==expected,('rewrite contract',c['name'],expected,row)
print(len(rows),'cases;',sum(x['exact'] for x in rows),'exact')
