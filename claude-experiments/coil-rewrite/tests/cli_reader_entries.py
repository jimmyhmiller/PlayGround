"""Reader-provider run entries: raw bytes, context, stack and source output."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--name',default='')
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+env['PATH'])
prefix='(module runner) (import "coil.primitive" :as p) '
provider='(reader-provider "runner" read-source) '
context=provider+'(defn read-source [(context Code)] (-> Code) `(do (module generated) (context ~context)))'
generate=provider+'(defn read-source [(context Code)] (-> Code) `(do (module generated) (defn* ~(p/datum->syntax context "main") [] (-> i64) 42)))'
def ctx(path,text,package=""):
 return '(read-context '+json.dumps(path)+' '+json.dumps(text)+' entry (read-inputs (read-input '+json.dumps(path)+' '+json.dumps(text)+' entry)) (reader-args) (read-package '+json.dumps(package)+'))'
cases=[]
def add(name,body,stdout='',exit=0,stderr='',inputs=(),stdin='foreign [ { syntax',files=None,flags=(),roundtrip=None,environment=None):
 cases.append(dict(name=name,body=body,stdout=stdout,exit=exit,stderr=stderr,inputs=inputs,stdin=stdin,files=files or {},flags=flags,roundtrip=roundtrip,environment=environment or {}))
add('raw-stdin-context',context,'(module generated)\n(context '+ctx('/dev/stdin','foreign [ { syntax')+')\n')
add('raw-dash-context',context,'(module generated)\n(context '+ctx('/dev/stdin','foreign [ { syntax')+')\n',inputs=('-',))
add('raw-empty-stdin',context,'(module generated)\n(context '+ctx('/dev/stdin','')+')\n',stdin='')
add('raw-named-context',context,'(module generated)\n(context '+ctx('data.input','foreign [ { syntax')+')\n',inputs=('data.input',),files={'data.input':'foreign [ { syntax'})
add('raw-two-inputs',context,'\n'.join('(module generated)\n(context '+ctx(path,text)+')\n' for path,text in [('one.input','['),('two.input','{')]),inputs=('one.input','two.input'),files={'one.input':'[','two.input':'{'})
text='quoted "text"\n\\backslash\tend'
add('raw-string-escaping',context,'(module generated)\n(context '+ctx('/dev/stdin',text)+')\n',stdin=text)
add('reader-generated-source',generate,'(module generated)\n(defn* main [] (-> i64) 42)\n',roundtrip=42)
add('reader-transform-chain',generate+'(defn identity [(program Code)] (-> Code) program) (transform identity)','((generated (defn* main [] (-> i64) 42)))\n')
add('reader-checker-return-ignored',generate+'(defn inspect [(program Code)] (-> Code) `ignored) (checker inspect)','(module generated)\n(defn* main [] (-> i64) 42)\n')
add('reader-empty-output',provider+'(defn read-source [(context Code)] (-> Code) `(do))','(module stdin)\n')
add('reader-implicit-module',provider+'(defn read-source [(context Code)] (-> Code) `(do (value 42)))','(module stdin)\n(value 42)\n')
add('missing-reader-function',provider,exit=1,stderr="error: reader provider 'read-source' was not found as a unique Code-signed function\n")
add('duplicate-reader-provider',generate+provider,exit=1,stderr='error: reader-provider: this file declares more than one reader provider\n')
add('ordinary-main-suppresses-reader',generate+'(defn main [] (-> i64) 42)',exit=42,stdin='')
add('duplicate-reader-with-ordinary-main',generate+provider+'(defn main [] (-> i64) 42)',exit=1,stderr='error: reader-provider: this file declares more than one reader provider\n')
# The provider module is loaded through the normal module mapping, not an
# entry-file wrapper or a copied helper implementation.
external='(module external) (import "coil.primitive" :as p) (defn read-source [(context Code)] (-> Code) `(do (module generated) (value 42)))'
add('external-provider-module','(reader-provider "external" read-source)','(module generated)\n(value 42)\n',files={'external.coil':external},environment={'COIL_NAMESPACE_ROOTS':'','COIL_MODULE_MAP':'external=external.coil\n'})
manifest='[package]\nname="runner"\nentry="main.coil"\nsource-roots=["."]\n'
add('reader-project-package-context',context,'(module generated)\n(context '+ctx('/dev/stdin','foreign [ { syntax','<case>/Coil.toml')+')\n',files={'Coil.toml':manifest})
add('reader-dependency-package-context',context,'(module generated)\n(context '+ctx('dep/src/raw.input','[','<case>/dep/Coil.toml')+')\n',inputs=('dep/src/raw.input',),files={'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n','dep/Coil.toml':'[package]\nname="dep"\nsource-roots=["src"]\n','dep/src/raw.input':'[','dep/src/empty.coil':'(module dep.empty)'})
# One direct reader command owns one native image across all its input files.
step='(defn compute [] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell))) '
add('reader-native-static-lifetime',provider+step+'(defn read-source [(context Code)] (-> Code) `(do (value ~(compute))))','(module one)\n(value 1)\n\n(module two)\n(value 2)\n',inputs=('one.input','two.input'),files={'one.input':'one','two.input':'two'})
add('reader-constant-occurrence-lifetime',provider+step+'(const VALUE (compute)) (defn read-source [(context Code)] (-> Code) `(do (values ~VALUE ~VALUE)))','(module one)\n(values 1 1)\n\n(module two)\n(values 1 1)\n',inputs=('one.input','two.input'),files={'one.input':'one','two.input':'two'})
rows=[]
with tempfile.TemporaryDirectory(prefix='reader-entries-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and a.name!=c['name']:continue
  folder=Path(temp)/c['name'];folder.mkdir();(folder/'main.coil').write_text(prefix+c['body'])
  for name,text in c['files'].items():
   f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(text)
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   run=subprocess.run([str(binary.resolve()),'run','main.coil',*c['flags'],*c['inputs']],cwd=folder,env={**env,**c['environment']},input=c['stdin'],text=True,capture_output=True,timeout=120)
   row[label]=dict(exit=run.returncode,stdout=run.stdout.replace(str(folder),'<case>'),stderr=run.stderr.replace(str(folder),'<case>'))
   if c['roundtrip'] is not None and run.returncode==0:
    f=folder/'generated.coil';f.write_text(run.stdout)
    try:
     r=subprocess.run([str(binary.resolve()),'run','generated.coil'],cwd=folder,env=env,text=True,capture_output=True,timeout=120)
     row[label]['roundtrip']=dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr)
    finally:f.unlink()
  row['exact']=row['reference']==row['candidate'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row,flush=True)
  expected=dict(exit=c['exit'],stdout=c['stdout'],stderr=c['stderr'])
  if c['roundtrip'] is not None:expected['roundtrip']=dict(exit=c['roundtrip'],stdout='',stderr='')
  assert row['reference']==expected,('original contract',c['name'],expected,row)
  assert row['candidate']==expected,('rewrite contract',c['name'],expected,row)
print(len(rows),'exact reader-entry contracts')
