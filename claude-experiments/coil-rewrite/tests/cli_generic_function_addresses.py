"""Contextual generic function addresses retain exact types, bounds and ownership."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--name',default='');p.add_argument('--observe',action='store_true');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'scalar',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T] [(x '
            'T)] (-> T) x) (export-c answer) (defn answer [] (-> (fnptr (cc/C) [i64] i64)) (p/fnptr-of '
            'selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t);extern Fn answer(void);int main(void){return (int)answer()(42);}'},
 {'name': 'reference',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T] [(x '
            'T)] (-> T) x) (export-c answer) (defn answer [] (-> (fnptr (cc/C) [(ref i64)] (ref i64))) '
            '(p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t*(*Fn)(int64_t*);extern Fn answer(void);int main(void){int64_t v=42;int64_t* '
       'p=answer()(&v);return p==&v?(int)*p:1;}',
  'original-bug': 'generic-fnptr-context-erases-reference-type-arguments'},
 {'name': 'aggregate-copy',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (defn selected [T] [(x T)] (-> T) x) (export-c answer) (defn answer [] (-> '
            '(fnptr (cc/C) [Value] Value)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;typedef Value(*Fn)(Value);extern Fn answer(void);int '
       'main(void){Value v=answer()((Value){20,22});return (int)(v.x+v.y);}'},
 {'name': 'declared-borrow',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Box [T] '
            '[(value T)]) (defn selected [T] [(x (ref (Box T)))] (-> T) (.value x)) (export-c answer) (defn '
            'answer [] (-> (fnptr (cc/C) [(ref (Box i64))] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t value;} Box;typedef int64_t(*Fn)(Box*);extern Fn answer(void);int '
       'main(void){Box b={42};return (int)answer()(&b);}'},
 {'name': 'declared-value',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Box [T] '
            '[(value T)]) (defn selected [T] [(x (Box T))] (-> T) (.value x)) (export-c answer) (defn answer '
            '[] (-> (fnptr (cc/C) [(Box i64)] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t value;} Box;typedef int64_t(*Fn)(Box);extern Fn answer(void);int '
       'main(void){return (int)answer()((Box){42});}'},
 {'name': 'constant-extent',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T (const '
            'N i64)] [(x (ptr (array T N)))] (-> i64) (if (= N 2) 42 1)) (export-c answer) (defn answer [] '
            '(-> (fnptr (cc/C) [(ptr (array i64 2))] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t(*)[2]);extern Fn answer(void);int main(void){int64_t '
       'x[2]={20,22};return (int)answer()(&x);}'},
 {'name': 'pack-empty',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [Head '
            'Args... R] [(head Head) (args Args...) ... (tail R)] (-> R) tail) (export-c answer) (defn '
            'answer [] (-> (fnptr (cc/C) [i64 i64] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t,int64_t);extern Fn answer(void);int main(void){return '
       '(int)answer()(0,42);}',
  'original-bug': 'generic-fnptr-pack-context-uses-unexpanded-arity'},
 {'name': 'pack-middle',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [Head '
            'Args... R] [(head Head) (args Args...) ... (tail R)] (-> R) tail) (export-c answer) (defn '
            'answer [] (-> (fnptr (cc/C) [i64 i32 f64 i64] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t,int32_t,double,int64_t);extern Fn answer(void);int main(void){return '
       '(int)answer()(0,2,3.0,42);}',
  'original-bug': 'generic-fnptr-pack-context-uses-unexpanded-arity'},
 {'name': 'trait-bound',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (deftrait Read [Self] '
            '(read [(x Self)] (-> i64))) (impl Read i64 (read [(x i64)] (-> i64) x)) (defn selected [(T '
            'Read)] [(x T)] (-> i64) (read x)) (export-c answer) (defn answer [] (-> (fnptr (cc/C) [i64] '
            'i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t);extern Fn answer(void);int main(void){return (int)answer()(42);}'},
 {'name': 'applied-bound',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (deftrait Read [Self '
            'Out] (read [(x Self)] (-> Out))) (impl Read i64 (read [(x i64)] (-> i32) (cast i32 x))) (defn '
            'selected [(T (Read U)) U] [(x T)] (-> U) (read x)) (export-c answer) (defn answer [] (-> (fnptr '
            '(cc/C) [i64] i32)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int32_t(*Fn)(int64_t);extern Fn answer(void);int main(void){return (int)answer()(42);}'},
 {'name': 'result-only',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64) (z i64)]) (defn selected [T] [] (-> T) (p/zeroed T)) (export-c answer) (defn '
            'answer [] (-> (fnptr (cc/C) [] Value)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;typedef Value(*Fn)(void);extern Fn answer(void);int '
       'main(void){Value v=answer()();return v.x==0&&v.y==0&&v.z==0?42:1;}'},
 {'name': 'nested-function',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T R] [(f '
            '(fnptr (cc/C) [T] R))] (-> (fnptr (cc/C) [T] R)) f) (export-c answer) (defn answer [] (-> '
            '(fnptr (cc/C) [(fnptr (cc/C) [i64] i64)] (fnptr (cc/C) [i64] i64))) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Inner)(int64_t);typedef Inner(*Fn)(Inner);static int64_t inc(int64_t x){return '
       'x+1;}extern Fn answer(void);int main(void){return (int)answer()(inc)(41);}'},
 {'name': 'constant-signature',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T (const '
            'N i64)] [(x (ptr (array T N)))] (-> i64) 42) (export-c answer) (defn answer [] (-> (fnptr '
            '(cc/C) [(ptr (array i64 2))] i64)) (p/fnptr-of selected))',
  'c': '#include <stdint.h>\n'
       'typedef int64_t(*Fn)(int64_t(*)[2]);extern Fn answer(void);int main(void){int64_t '
       'x[2]={20,22};return (int)answer()(&x);}'},
 {'name': 'affine-value',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Resource '
            '[(value i64)]) (defn counter [] (-> (ptr i64)) (p/alloc-static i64)) (impl Drop Resource (drop '
            '[(x (mut Resource))] (-> void) (store! (counter) (+ (load (counter)) 1)))) (defn selected [(x '
            'Resource)] (-> i64) (.value x)) (export-c answer count) (defn answer [] (-> (fnptr (cc/C) '
            '[Resource] i64)) (p/fnptr-of selected)) (defn count [] (-> i64) (load (counter)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t value;} Resource;typedef int64_t(*Fn)(Resource);extern Fn answer(void);extern '
       'int64_t count(void);int main(void){return answer()((Resource){42})==42&&count()==1?42:1;}'}]
invalid=[{'name': 'conflicting-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T] [(x '
            'T)] (-> T) x) (defn expose [] (-> (fnptr (cc/C) [i64] f64)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'wrong-arity',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T] [(x '
            'T)] (-> T) x) (defn expose [] (-> (fnptr (cc/C) [i64 i64] i64)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'conflicting-arguments',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T] [(x '
            'T) (y T)] (-> T) x) (defn expose [] (-> (fnptr (cc/C) [i64 i32] i64)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'missing-generic',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected [T U] [(x '
            'T)] (-> T) x) (defn expose [] (-> (fnptr (cc/C) [i64] i64)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'missing-bound',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (deftrait Read [Self] '
            '(read [(x Self)] (-> i64))) (impl Read i64 (read [(x i64)] (-> i64) x)) (defn selected [(T '
            'Read)] [(x T)] (-> i64) (read x)) (defn expose [] (-> (fnptr (cc/C) [f64] i64)) (p/fnptr-of '
            'selected))',
  'status': 1},
 {'name': 'wrong-convention',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defn selected :cc '
            '(cc/Fast) [T] [(x T)] (-> T) x) (defn expose [] (-> (fnptr (cc/C) [i64] i64)) (p/fnptr-of '
            'selected))',
  'status': 1},
 {'name': 'bound-output-conflict',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (deftrait Read [Self '
            'Out] (read [(x Self)] (-> Out))) (impl Read i64 (read [(x i64)] (-> i32) (cast i32 x))) (defn '
            'selected [(T (Read U)) U] [(x T)] (-> U) (read x)) (defn expose [] (->  (fnptr (cc/C) [i64] '
            'bool)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'deferred-owner-borrow',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Box [T] '
            '[(value T)]) (defn selected [T] [(x (Box T))] (-> T) (.value x)) (export-c answer) (defn answer '
            '[] (-> (fnptr (cc/C) [(ref (Box i64))] i64)) (p/fnptr-of selected))',
  'status': 1},
 {'name': 'affine-borrow',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Resource '
            '[(value i64)]) (defn counter [] (-> (ptr i64)) (p/alloc-static i64)) (impl Drop Resource (drop '
            '[(x (mut Resource))] (-> void) (store! (counter) (+ (load (counter)) 1)))) (defn selected [(x '
            'Resource)] (-> i64) (.value x)) (defn expose [] (-> (fnptr (cc/C) [(ref Resource)] i64)) '
            '(p/fnptr-of selected))',
  'status': 1},
 {'name': 'generic-affine-borrow',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Resource '
            '[(value i64)]) (defn counter [] (-> (ptr i64)) (p/alloc-static i64)) (impl Drop Resource (drop '
            '[(x (mut Resource))] (-> void) (store! (counter) (+ (load (counter)) 1)))) (defstruct Box [T] '
            '[(value T)]) (defn selected [T] [(x (Box T))] (-> i64) 42) (defn expose [] (-> (fnptr (cc/C) '
            '[(ref (Box Resource))] i64)) (p/fnptr-of selected))',
  'status': 1}]
rows=[]
expected=dict(build=dict(exit=0,stdout='wrote out.o\n',stderr=''),link=dict(exit=0,stdout='',stderr=''),run=dict(exit=42,stdout='',stderr=''))
with tempfile.TemporaryDirectory(prefix='generic-addresses-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  name='execution/'+c['name']
  if a.name and not name.startswith(a.name):continue
  row=dict(case=name)
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);(folder/'caller.c').write_text(c['c']);z={}
   for phase,argv in [('build',[str(binary.resolve()),'emit-obj','main.coil','-o','out.o']),('link',['cc','caller.c','out.o','-o','program']),('run',[str(folder/'program')])]:
    q=subprocess.run(argv,cwd=folder,env=E,capture_output=True,text=True,timeout=120);z[phase]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
    if phase!='run' and q.returncode:break
   row[label]=z
  if 'original-bug' in c:
   assert row['reference']['build']['exit']==1 and 'error:' in row['reference']['build']['stderr'],('original bug contract',row)
   row['original-bug']=c['original-bug']
  else:assert row['reference']==expected,('original contract',row)
  row['matches']=row['candidate']==expected;rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(name,row['matches'],flush=True)
 for c in invalid:
  name='validation/'+c['name']
  if a.name and not name.startswith(a.name):continue
  row=dict(case=name)
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);z={}
   for command in ['check','emit-obj']:
    q=subprocess.run([str(binary.resolve()),command,'main.coil'],cwd=folder,env=E,capture_output=True,text=True,timeout=120)
    z[command]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
   row[label]=z
  assert all(x['exit']==c['status'] for x in row['reference'].values()),('original validation contract',row)
  row['matches']=all(x['exit']==c['status'] for x in row['candidate'].values());rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(name,row['matches'],flush=True)
failed=[x['case'] for x in rows if not x['matches']]
print(len(rows),'generic address cases;',len(rows)-len(failed),'passing;',len(failed),'remaining:',failed)
if not a.observe:assert not failed,('rewrite compatibility gaps',failed)
