"""Public LLVM artifact contracts; compare behavior and execute emitted code.

IR text and object bytes are intentionally compiler-specific. Both products must
verify, link, and run with the expected status. --observe records remaining gaps.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']: p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='');a=p.parse_args()
a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
main='(module app) (defn main [] (-> i64) 42)'
cases=[]
def add(name,command='emit-obj',source=main,flags=(),file='main.coil',output='main.o',stdout=None,stderr='',status=0,run=42,files=None):
 cases.append(dict(name=name,command=command,source=source,flags=flags,file=file,output=output,stdout=stdout,stderr=stderr,status=status,run=run,files=files or {}))
add('object-default')
add('object-explicit',flags=('-o','custom.o'),output='custom.o')
add('object-quiet',flags=('--quiet',),stdout='')
add('object-o0',flags=('-O0',))
add('object-o2',flags=('-O2',))
add('object-directory-default',file='src/main.coil',output='src/main.o')
add('object-space-path',file='a folder/my main.coil',output='a folder/my main.o')
add('object-dot-directory',file='src.v1/main',output='src.v1/main.o')
add('object-null',flags=('-o','/dev/null'),output=None,stdout='',stderr='note: -o /dev/null: compile-check only, no object written\n',run=None)
add('object-output-directory-missing',flags=('-o','absent/out.o'),output=None,stdout='',stderr="error: could not write object file 'absent/out.o': cannot create its temporary directory; check that the parent directory exists and is writable\n",status=1,run=None)
for name,source in [('empty','(module app)'),('library','(module app) (defn answer [] (-> i64) 42)'),('unused-Code','(module app) (defn helper [(x Code)] (-> Code) x) (defn answer [] (-> i64) 42)')]:
 add('object-'+name,source=source,run=None)
 add('ir-'+name,command='emit-ir',source=source,output=None,run=None)
for command in ['emit-ir','dump-ir']:
 add(command,command=command,output=None)
add('object-exported-library',source='(module app) (export-c answer) (defn answer [] (-> i64) 42)',run=None,files={'caller.c':'#include <stdint.h>\nextern int64_t answer(void);\nint main(void) { return (int)answer(); }\n'})
add('object-exported-alias',source='(module app) (export-c [answer :as "public_answer"]) (defn answer [] (-> i64) 42)',run=None,files={'caller.c':'#include <stdint.h>\nextern int64_t public_answer(void);\nint main(void) { return (int)public_answer(); }\n'})
rows=[]
def invoke(argv,folder):
 q=subprocess.run(argv,cwd=folder,env=E,capture_output=True,text=True,timeout=120)
 return dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
with tempfile.TemporaryDirectory(prefix='artifact-contracts-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True)
   f=folder/c['file'];f.parent.mkdir(parents=True,exist_ok=True);f.write_text(c['source'])
   for name,source in c['files'].items():(folder/name).write_text(source)
   z=invoke([str(binary.resolve()),c['command'],c['file'],*c['flags']],folder)
   if c['command'] in ['emit-ir','dump-ir'] and z['exit']==0:
    ir=folder/'program.ll';ir.write_text(z.pop('stdout'));z['ir_sha256']=hashlib.sha256(ir.read_bytes()).hexdigest()
    z['verify']=invoke(['/opt/homebrew/opt/llvm/bin/opt','-passes=verify','-disable-output',str(ir)],folder)
    if c['run'] is not None:
     z['link']=invoke(['/opt/homebrew/opt/llvm/bin/clang','-Wno-override-module','-x','ir',str(ir),'-o','program'],folder)
     if z['link']['exit']==0:z['run']=invoke([str(folder/'program')],folder)
   elif c['output'] is not None:
    obj=folder/c['output'];z['object']=obj.is_file()
    if obj.is_file() and (c['run'] is not None or c['files']):
     z['link']=invoke(['cc',str(obj),*list(c['files']),'-o','program'],folder)
     if z['link']['exit']==0:z['run']=invoke([str(folder/'program')],folder)
   # Preserve semantic observations while excluding compiler-specific IR bytes.
   actual={k:v for k,v in z.items() if k!='ir_sha256'}
   if c['command'] in ['emit-ir','dump-ir']:
    expected=dict(exit=c['status'],stderr=c['stderr'],verify=dict(exit=0,stdout='',stderr=''))
    if c['run'] is not None:expected.update(link=dict(exit=0,stdout='',stderr=''),run=dict(exit=c['run'],stdout='',stderr=''))
   else:
    text=c['stdout'] if c['stdout'] is not None else 'wrote '+c['output']+'\n'
    expected=dict(exit=c['status'],stdout=text,stderr=c['stderr'])
    if c['output'] is not None:expected['object']=True
    if c['run'] is not None or c['files']:expected.update(link=dict(exit=0,stdout='',stderr=''),run=dict(exit=42 if c['run'] is None else c['run'],stdout='',stderr=''))
   row[label]=z;row[label+'-passes']=actual==expected
   if label=='reference':assert row[label+'-passes'],('original contract',c['name'],expected,actual)
  row['compatible']=row['candidate-passes'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row['compatible'],flush=True)
  if not a.observe:assert row['candidate-passes'],('rewrite contract',row)
print(len(rows),'artifact contracts;',sum(x['compatible'] for x in rows),'compatible')
