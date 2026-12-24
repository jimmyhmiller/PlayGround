"""Foreign aggregate calls must obey the ABI of independently compiled C code."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--name',default='');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
base='(module app) '
cases=[]
def add(name,fields,c_fields,extern,body,c):cases.append(dict(name=name,source=base+'(defstruct Value '+fields+') '+extern+' (defn main [] (-> i64) '+body+')',c='#include <stdint.h>\n#include <stdbool.h>\ntypedef struct{'+c_fields+'} Value;\n'+c))
add('integer-pair','[(x i64) (y i64)]','int64_t x,y;','(extern foreign [Value] (-> i64))','(foreign (Value :x 20 :y 22))','int64_t foreign(Value v){return v.x+v.y;}')
add('float-pair','[(x f64) (y f64)]','double x,y;','(extern foreign [Value] (-> i64))','(foreign (Value :x 20.0 :y 22.0))','int64_t foreign(Value v){return (int64_t)(v.x+v.y);}')
add('mixed-pair','[(x f64) (y i64)]','double x;int64_t y;','(extern foreign [Value] (-> i64))','(foreign (Value :x 20.0 :y 22))','int64_t foreign(Value v){return (int64_t)v.x+v.y;}')
add('large-arg','[(x i64) (y i64) (z i64)]','int64_t x,y,z;','(extern foreign [Value] (-> i64))','(foreign (Value :x 10 :y 12 :z 20))','int64_t foreign(Value v){return v.x+v.y+v.z;}')
add('large-copy','[(x i64) (y i64) (z i64)]','int64_t x,y,z;','(extern foreign [Value] (-> void))','(let [v (Value :x 10 :y 12 :z 20)] (foreign v) (+ (+ (.x v) (.y v)) (.z v)))','volatile int64_t sink;void foreign(Value v){v.x=99;sink=v.x;}')
add('return-pair','[(x i64) (y i64)]','int64_t x,y;','(extern foreign [] (-> Value))','(let [v (foreign)] (+ (.x v) (.y v)))','Value foreign(void){return (Value){20,22};}')
add('return-float','[(x f64) (y f64)]','double x,y;','(extern foreign [] (-> Value))','(let [v (foreign)] (cast i64 (+ (.x v) (.y v))))','Value foreign(void){return (Value){20.0,22.0};}')
add('return-large','[(x i64) (y i64) (z i64)]','int64_t x,y,z;','(extern foreign [] (-> Value))','(let [v (foreign)] (+ (+ (.x v) (.y v)) (.z v)))','Value foreign(void){return (Value){10,12,20};}')
add('both-directions','[(x i64) (y i64) (z i64)]','int64_t x,y,z;','(extern foreign [Value] (-> Value))','(let [v (Value :x 9 :y 12 :z 20) out (foreign v)] (if (= (.x v) 9) (+ (+ (.x out) (.y out)) (.z out)) 1))','Value foreign(Value v){v.x+=1;return v;}')
for name,ct,cl,lit,cast in [('integer-pressure','int64_t','i64','1',''),('float-pressure','double','f64','1.0','cast')]:
 expr='v.x+v.y'
 for i in range(7):expr='a'+str(i)+'+'+expr
 add(name,'[(x '+cl+') (y '+cl+')] ',ct+' x,y;','(extern foreign ['+' '.join([cl]*7+['Value'])+'] (-> i64))','(foreign '+' '.join([lit]*7)+' (Value :x '+('15.0' if cast else '15')+' :y '+('20.0' if cast else '20')+'))','int64_t foreign('+','.join(ct+' a'+str(i) for i in range(7))+',Value v){return (int64_t)('+expr+');}')
cases += [
 dict(name='array-argument',source='(module app) (extern foreign [(array i64 2)] (-> i64)) (defn main [] (-> i64) (foreign [20 22]))',
      c='#include <stdint.h>\ntypedef struct{int64_t x[2];} Value;int64_t foreign(Value v){return v.x[0]+v.x[1];}'),
 dict(name='array-result',source='(module app) (extern foreign [] (-> (array i64 2))) (defn main [] (-> i64) (let [v (foreign)] (+ (get v 0) (get v 1))))',
      c='#include <stdint.h>\ntypedef struct{int64_t x[2];} Value;Value foreign(void){return (Value){{20,22}};}')]
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
rows=[]
with tempfile.TemporaryDirectory(prefix='c-foreign-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  folder=Path(temp)/c['name'];folder.mkdir();(folder/'main.coil').write_text(c['source']);(folder/'foreign.c').write_text(c['c'])
  # Keep the callee's mutation of a by-value large argument observable.
  subprocess.run(['cc','-O0','-c','foreign.c','-o','foreign.o'],cwd=folder,env=E,capture_output=True,text=True,check=True)
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   q=subprocess.run([str(binary.resolve()),'build','main.coil','-O2','--quiet','-o',label,'--link-flag',str(folder/'foreign.o')],cwd=folder,env=E,capture_output=True,text=True,timeout=120)
   z=dict(build=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>')))
   if q.returncode==0:
    q=subprocess.run([str(folder/label)],capture_output=True,text=True,timeout=30);z['run']=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
   row[label]=z
  rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row['candidate']==row['reference'],flush=True)
  expected=dict(build=dict(exit=0,stdout='',stderr=''),run=dict(exit=42,stdout='',stderr=''))
  assert row['reference']==expected,('original contract',row)
  assert row['candidate']==expected,('rewrite contract',row)
print(len(rows),'foreign C execution cases')
