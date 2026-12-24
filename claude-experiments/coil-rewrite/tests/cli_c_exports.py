"""C exports must link with independent C callers under the target ABI."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--name',default='');p.add_argument('--observe',action='store_true');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'scalar',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [] (-> i64) 42)',
  'c': '#include <stdint.h>\n#include <stdbool.h>\nextern int64_t answer(void); int main(void){return (int)answer();}'},
 {'name': 'alias',
  'source': '(module app) (import "coil.primitive" :as p) (export-c [answer :as "public_answer"]) (defn answer [] (-> '
            'i64) 42)',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int64_t public_answer(void); int main(void){return (int)public_answer();}'},
 {'name': 'pointer',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [(x (ptr i64))] (-> i64) (+ '
            '(load x) 1))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int64_t answer(int64_t*); int main(void){int64_t x=41;return (int)answer(&x);}'},
 {'name': 'signed-byte',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [(x i8)] (-> i8) x)',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int8_t answer(int8_t); int main(void){return answer(-42)==-42?42:1;}'},
 {'name': 'unsigned-byte',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [(x u8)] (-> u8) x)',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern uint8_t answer(uint8_t); int main(void){return answer(242)==242?42:1;}'},
 {'name': 'bool',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [(x bool)] (-> bool) (not x))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern bool answer(bool); int main(void){return answer(false)&&!answer(true)?42:1;}'},
 {'name': 'float',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [(x f64)] (-> f64) (+ x 1.0))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern double answer(double); int main(void){return answer(41.0)==42.0?42:1;}'},
 {'name': 'integer-pair',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64)]) (defn '
            'answer [(v Value)] (-> i64) (+ (.x v) (.y v)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y;} Value; extern int64_t answer(Value); int main(void){return '
       '(int)answer((Value){20,22});}'},
 {'name': 'float-pair',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x f64) (y f64)]) (defn '
            'answer [(v Value)] (-> i64) (cast i64 (+ (.x v) (.y v))))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{double x,y;} Value; extern int64_t answer(Value); int main(void){return '
       '(int)answer((Value){20.0,22.0});}'},
 {'name': 'mixed-pair',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x f64) (y i64)]) (defn '
            'answer [(v Value)] (-> i64) (+ (cast i64 (.x v)) (.y v)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{double x; int64_t y;} Value; extern int64_t answer(Value); int main(void){return '
       '(int)answer((Value){20.0,22});}'},
 {'name': 'large-struct',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64) (z '
            'i64)]) (defn answer [(v Value)] (-> i64) (+ (+ (.x v) (.y v)) (.z v)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y,z;} Value; extern int64_t answer(Value); int main(void){return '
       '(int)answer((Value){10,12,20});}'},
 {'name': 'return-integer-pair',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64)]) (defn '
            'answer [] (-> Value) (Value :x 20 :y 22))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y;} Value; extern Value answer(void); int main(void){Value v=answer();return '
       '(int)(v.x+v.y);}'},
 {'name': 'return-float-pair',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x f64) (y f64)]) (defn '
            'answer [] (-> Value) (Value :x 20.0 :y 22.0))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{double x,y;} Value; extern Value answer(void); int main(void){Value v=answer();return '
       '(int)(v.x+v.y);}'},
 {'name': 'return-large-struct',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64) (z '
            'i64)]) (defn answer [] (-> Value) (Value :x 10 :y 12 :z 20))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y,z;} Value; extern Value answer(void); int main(void){Value v=answer();return '
       '(int)(v.x+v.y+v.z);}'},
 {'name': 'static-lifetime',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defn answer [] (-> i64) (let [cell '
            '(p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int64_t answer(void); int main(void){return answer()==1&&answer()==2?42:1;}'},
 {'name': 'small-aggregate',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i8)]) (defn answer '
            '[(v Value)] (-> Value) v)',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int8_t x;} Value; extern Value answer(Value); int main(void){Value '
       'v=answer((Value){-42});return v.x==-42?42:1;}'},
 {'name': 'result-with-bool',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64) (z '
            'i64)]) (defn answer [(choose bool)] (-> Value) (if choose (Value :x 10 :y 12 :z 20) (Value :x 0 :y 0 :z '
            '0)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y,z;} Value; extern Value answer(bool); int main(void){Value v=answer(true);return '
       '(int)(v.x+v.y+v.z);}'},
 {'name': 'alias-shares-static',
  'source': '(module app) (import "coil.primitive" :as p) (export-c [answer :as "one"] [answer :as "two"]) (defn '
            'answer [] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell)))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int64_t one(void),two(void); int main(void){return one()==1&&two()==2?42:1;}'},
 {'name': 'qualified-export',
  'source': '(module lib) (defn answer [] (-> i64) 42) (module app) (import "lib" :as lib) (export-c lib/answer)',
  'c': '#include <stdint.h>\n#include <stdbool.h>\nextern int64_t answer(void); int main(void){return (int)answer();}'},
 {'name': 'generated-export',
  'source': '(module app) (import "coil.primitive" :as p) (defn emit [] (-> Code) `(defn* ~(p/syntax->datum \'answer) [] (-> i64) 42)) '
            '(emit) (export-c answer)',
  'c': '#include <stdint.h>\n#include <stdbool.h>\nextern int64_t answer(void); int main(void){return (int)answer();}'},
 {'name': 'integer-register-pressure',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x i64) (y i64)]) (defn '
            'answer [(a0 i64) (a1 i64) (a2 i64) (a3 i64) (a4 i64) (a5 i64) (a6 i64) (v Value)] (-> i64) (+ a6 (+ a5 (+ '
            'a4 (+ a3 (+ a2 (+ a1 (+ a0 (+ (.x v) (.y v))))))))))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t x,y;} Value; extern int64_t '
       'answer(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,Value); int main(void){return '
       '(int)answer(1,1,1,1,1,1,1,(Value){15,20});}'},
 {'name': 'float-register-pressure',
  'source': '(module app) (import "coil.primitive" :as p) (export-c answer) (defstruct Value [(x f64) (y f64)]) (defn '
            'answer [(a0 f64) (a1 f64) (a2 f64) (a3 f64) (a4 f64) (a5 f64) (a6 f64) (v Value)] (-> i64) (cast i64 (+ '
            'a6 (+ a5 (+ a4 (+ a3 (+ a2 (+ a1 (+ a0 (+ (.x v) (.y v)))))))))))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{double x,y;} Value; extern int64_t '
       'answer(double,double,double,double,double,double,double,Value); int main(void){return '
       '(int)answer(1.0,1.0,1.0,1.0,1.0,1.0,1.0,(Value){15,20});}'}]

cases+=[{'name': 'default-dash-symbol',
  'source': '(module app) (export-c my-answer) (defn my-answer [] (-> i64) 42)',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'extern int64_t my_answer(void); int main(void){return (int)my_answer();}'},
 {'name': 'generic-struct-result',
  'source': '(module app) (export-c answer) (defstruct Box [T] [(value T)]) (defn answer [] (-> (Box i64)) (Box :value '
            '42))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef struct{int64_t value;} Box; extern Box answer(void); int main(void){return (int)answer().value;}'},
 {'name': 'function-pointer-param',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (export-c answer) (defn answer [(f '
            '(fnptr (cc/C) [i64] i64))] (-> i64) (p/call-ptr f 41))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'static int64_t inc(int64_t x){return x+1;} extern int64_t answer(int64_t(*)(int64_t)); int main(void){return '
       '(int)answer(inc);}'},
 {'name': 'function-pointer-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (export-c answer) (defn inc [(x '
            'i64)] (-> i64) (+ x 1)) (defn answer [] (-> (fnptr (cc/C) [i64] i64)) (p/fnptr-of inc))',
  'c': '#include <stdint.h>\n'
       '#include <stdbool.h>\n'
       'typedef int64_t(*Fn)(int64_t); extern Fn answer(void); int main(void){return (int)answer()(41);}'}]
cases+=[{'name':'return-interposer',
 'source':'(module app) (defstruct Value [(x i64) (y i64) (z i64)]) (extern wrong :as "pub" [] (-> Value)) (export-c [answer :as "pub"] invoke) (defn answer [] (-> Value) (Value :x 10 :y 12 :z 20)) (defn invoke [] (-> i64) (let [v (wrong)] (+ (+ (.x v) (.y v)) (.z v))))',
 'c':'#include <stdint.h>\ntypedef struct{int64_t x,y,z;} Value; extern Value pub(void); extern int64_t invoke(void); int main(void){Value v=pub();return v.x==10&&v.y==12&&v.z==20?(int)invoke():1;}'}]
cases+=[{'name': 'interposer-width-result',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [] (-> i32)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> i64) 42) (defn invoke [] (-> i64) (cast i64 '
            '(wrong)))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(void),invoke(void);int main(void){return pub()==42?(int)invoke():1;}'},
 {'name': 'interposer-width-param',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [i32] (-> i64)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [(x i64)] (-> i64) (+ x 1)) (defn invoke [] (-> i64) '
            '(wrong (: 41 i32)))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(int64_t),invoke(void);int main(void){return pub(41)==42?(int)invoke():1;}'},
 {'name': 'interposer-narrow-result',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [] (-> i8)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> i64) -42) (defn invoke [] (-> i64) (if (= (cast '
            'i64 (wrong)) -42) 42 1))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(void),invoke(void);int main(void){return pub()==-42?(int)invoke():1;}'},
 {'name': 'interposer-unsigned-result',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [] (-> u8)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> u64) 242) (defn invoke [] (-> i64) (if (= '
            '(wrong) (: 242 u8)) 42 1))',
  'c': '#include <stdint.h>\n'
       'extern uint64_t pub(void);extern int64_t invoke(void);int main(void){return '
       'pub()==242?(int)invoke():1;}'},
 {'name': 'interposer-extension-result',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [] (-> u8)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> i8) -14) (defn invoke [] (-> i64) (if (= (wrong) '
            '(: 242 u8)) 42 1))',
  'c': '#include <stdint.h>\n'
       'extern int8_t pub(void);extern int64_t invoke(void);int main(void){return '
       'pub()==-14?(int)invoke():1;}'},
 {'name': 'interposer-extension-param',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [u8] (-> i64)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [(x i8)] (-> i64) (if (= x (: -14 i8)) 42 1)) (defn '
            'invoke [] (-> i64) (wrong (: 242 u8)))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(int8_t),invoke(void);int main(void){return pub(-14)==42?(int)invoke():1;}'},
 {'name': 'interposer-function-address',
  'source': '(module app) (import "coil.primitive" :as p) (extern wrong :as "pub" [] (-> i32)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> i64) 42) (defn invoke [] (-> i64) (cast i64 '
            '(p/call-ptr (p/fnptr-of wrong))))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(void),invoke(void);int main(void){return pub()==42?(int)invoke():1;}'},
 {'name': 'interposer-sret-width-param',
  'source': '(module app) (import "coil.primitive" :as p) (defstruct Value [(x i64) (y i64) (z i64)]) '
            '(extern wrong :as "pub" [i32] (-> Value)) (export-c [answer :as "pub"] invoke) (defn answer [(x '
            'i64)] (-> Value) (Value :x x :y 12 :z 20)) (defn invoke [] (-> i64) (let [v (wrong (: 10 i32))] '
            '(+ (+ (.x v) (.y v)) (.z v))))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;extern Value pub(int64_t);extern int64_t invoke(void);int '
       'main(void){Value v=pub(10);return v.x+v.y+v.z==42?(int)invoke():1;}'},
 {'name': 'interposer-multiple-declarations',
  'source': '(module app) (extern a :as "pub" [] (-> i32)) (extern b :as "pub" [] (-> i16)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> i64) 21) (defn invoke [] (-> i64) (+ (cast i64 '
            '(a)) (cast i64 (b))))',
  'c': '#include <stdint.h>\n'
       'extern int64_t pub(void),invoke(void);int main(void){return pub()==21?(int)invoke():1;}'}]
rows=[]
with tempfile.TemporaryDirectory(prefix='c-exports-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);(folder/'caller.c').write_text(c['c']);z={}
   for phase,argv in [('build',[str(binary.resolve()),'emit-obj','main.coil','-o','out.o']),('link',['cc','caller.c','out.o','-o','program']),('run',[str(folder/'program')])]:
    q=subprocess.run(argv,cwd=folder,env=E,capture_output=True,text=True,timeout=120);z[phase]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
    if phase!='run' and q.returncode:break
   row[label]=z
  expected=dict(build=dict(exit=0,stdout='wrote out.o\n',stderr=''),link=dict(exit=0,stdout='',stderr=''),run=dict(exit=42,stdout='',stderr=''))
  row['exact']=row['candidate']==row['reference'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row['exact'],flush=True)
  if c['name']=='alias-shares-static':
   # coil-bugs/export-c-drops-second-symbol-alias: the original emits only `one`.
   assert row['reference']['build']==expected['build'] and row['reference']['link']['exit']==1 and '_two' in row['reference']['link']['stderr'],('original bug contract',row)
   row['original-bug']='export-c-drops-second-symbol-alias'
   a.output.write_text(json.dumps(rows,indent=2)+'\n')
  elif c['name']=='interposer-extension-result':
   # coil-bugs/export-c-inherits-extern-result-extension: public i8 gets zeroext.
   assert row['reference']['build']==expected['build'] and row['reference']['link']==expected['link'] and row['reference']['run']==dict(exit=1,stdout='',stderr=''),('original bug contract',row)
   row['original-bug']='export-c-inherits-extern-result-extension'
   a.output.write_text(json.dumps(rows,indent=2)+'\n')
  else:assert row['reference']==expected,('original contract',row)
  if not a.observe:assert row['candidate']==expected,('rewrite contract',row)
print(len(rows),'C export cases;',sum(x['exact'] for x in rows),'exact')
