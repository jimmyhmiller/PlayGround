"""C function pointers must obey source contracts and the independent caller ABI."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--name',default='');p.add_argument('--observe',action='store_true');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'incoming-pair-param',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [Value] i64))] (-> i64) '
            '(p/call-ptr f (Value :x 20 :y 22)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'static int64_t sum(Value v){return v.x+v.y;}extern int64_t answer(int64_t(*)(Value));int '
       'main(void){return (int)answer(sum);}'},
 {'name': 'incoming-pair-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [] Value))] (-> i64) (let [v '
            '(p/call-ptr f)] (+ (.x v) (.y v))))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'static Value make(void){return (Value){20,22};}extern int64_t answer(Value(*)(void));int '
       'main(void){return (int)answer(make);}'},
 {'name': 'incoming-large-both',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64) (z i64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [Value] Value))] (-> '
            'i64) (let [v (Value :x 9 :y 12 :z 20) out (p/call-ptr f v)] (if (= (.x v) 9) (+ (+ (.x out) (.y '
            'out)) (.z out)) 1)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;\n'
       'static Value change(Value v){v.x+=1;return v;}extern int64_t answer(Value(*)(Value));int '
       'main(void){return (int)answer(change);}'},
 {'name': 'outgoing-pair-param',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) (defn answer '
            '[] (-> (fnptr (cc/C) [Value] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){20,22});}'},
 {'name': 'outgoing-pair-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn make [] (-> Value) (Value :x 20 :y 22)) (defn answer [] '
            '(-> (fnptr (cc/C) [] Value)) (p/fnptr-of make))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef Value(*Fn)(void);extern Fn answer(void);int main(void){Value v=answer()();return '
       '(int)(v.x+v.y);}'},
 {'name': 'outgoing-borrow-param',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) (defn answer '
            '[] (-> (fnptr (cc/C) [(ref Value)] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value*);extern Fn answer(void);int main(void){Value v={20,22};return '
       '(int)answer()(&v);}'},
 {'name': 'outgoing-two-params',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [(v Value) (w Value)] (-> i64) (+ (.x v) (.y w))) '
            '(defn answer [] (-> (fnptr (cc/C) [Value Value] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value,Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){20,0},(Value){0,22});}'},
 {'name': 'outgoing-lambda',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn answer [] (-> (fnptr (cc/C) [Value] i64)) (fn [v] (+ (.x '
            'v) (.y v))))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){20,22});}'},
 {'name': 'foreign-address',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (extern sum [Value] (-> i64)) (export-c answer) (defn answer [] (-> (fnptr '
            '(cc/C) [Value] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'int64_t sum(Value v){return v.x+v.y;}typedef int64_t(*Fn)(Value);extern Fn answer(void);int '
       'main(void){return (int)answer()((Value){20,22});}'},
 {'name': 'incoming-float-pair',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'f64) (y f64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [Value] i64))] (-> i64) '
            '(p/call-ptr f (Value :x 20.0 :y 22.0)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{double x,y;} Value;\n'
       'static int64_t sum(Value v){return (int64_t)(v.x+v.y);}extern int64_t answer(int64_t(*)(Value));int '
       'main(void){return (int)answer(sum);}'},
 {'name': 'incoming-large-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64) (z i64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [] Value))] (-> i64) '
            '(let [v (p/call-ptr f)] (+ (+ (.x v) (.y v)) (.z v))))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;\n'
       'static Value make(void){return (Value){10,12,20};}extern int64_t answer(Value(*)(void));int '
       'main(void){return (int)answer(make);}'},
 {'name': 'outgoing-large-result',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64) (z i64)]) (export-c answer) (defn make [] (-> Value) (Value :x 10 :y 12 :z 20)) '
            '(defn answer [] (-> (fnptr (cc/C) [] Value)) (p/fnptr-of make))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;\n'
       'typedef Value(*Fn)(void);extern Fn answer(void);int main(void){Value v=answer()();return '
       '(int)(v.x+v.y+v.z);}'},
 {'name': 'outgoing-large-param',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64) (z i64)]) (export-c answer) (defn sum [(v Value)] (-> i64) (+ (+ (.x v) (.y v)) '
            '(.z v))) (defn answer [] (-> (fnptr (cc/C) [Value] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y,z;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){10,12,20});}'},
 {'name': 'outgoing-explicit-generic',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [T] [(v T)] (-> i64) 42) (defn answer [] (-> (fnptr '
            '(cc/C) [Value] i64)) (p/fnptr-of sum [Value]))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){20,22});}'},
 {'name': 'outgoing-inferred-generic',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [T] [(v T)] (-> i64) 42) (defn answer [] (-> (fnptr '
            '(cc/C) [Value] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void);int main(void){return '
       '(int)answer()((Value){20,22});}'},
 {'name': 'incoming-loop',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn answer [(f (fnptr (cc/C) [Value] i64))] (-> i64) (let '
            '[(mut n) 0 (mut total) 0] (loop (when (= n 100000) (break)) (set! total (+ total (p/call-ptr f '
            '(Value :x 20 :y 22)))) (set! n (+ n 1))) (if (= total 4200000) 42 1)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'static int64_t sum(Value v){return v.x+v.y;}extern int64_t answer(int64_t(*)(Value));int '
       'main(void){return (int)answer(sum);}'},
 {'name': 'native-by-value-indirect',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) (defn answer '
            '[] (-> i64) (let [f (: (p/fnptr-of sum) (fnptr (cc/C) [Value] i64))] (p/call-ptr f (Value :x 20 '
            ':y 22))))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'extern int64_t answer(void);int main(void){return (int)answer();}'},
 {'name': 'constant-by-value-address',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) (const F (fnptr (cc/C) [Value] '
            'i64) (p/fnptr-of sum)) (export-c answer) (defn answer [] (-> i64) (p/call-ptr F (Value :x 20 :y '
            '22)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'extern int64_t answer(void);int main(void){return (int)answer();}'},
 {'name': 'two-native-owners',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer second) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) (defn '
            'sub [(v Value)] (-> i64) (- (.x v) (.y v))) (defn answer [] (-> (fnptr (cc/C) [Value] i64)) '
            '(p/fnptr-of sum)) (defn second [] (-> (fnptr (cc/C) [Value] i64)) (p/fnptr-of sub))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*Fn)(Value);extern Fn answer(void),second(void);int main(void){return '
       'answer()((Value){20,22})==42&&second()((Value){50,8})==42?42:1;}'},
 {'name': 'borrowed-and-value-views',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (export-c answer borrowed) (defn sum [(v Value)] (-> i64) (+ (.x v) (.y v))) '
            '(defn answer [] (-> (fnptr (cc/C) [Value] i64)) (p/fnptr-of sum)) (defn borrowed [] (-> (fnptr '
            '(cc/C) [(ref Value)] i64)) (p/fnptr-of sum))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;\n'
       'typedef int64_t(*ValueFn)(Value);typedef int64_t(*RefFn)(Value*);extern ValueFn answer(void);extern '
       'RefFn borrowed(void);int main(void){Value v={20,22};return '
       'answer()(v)==42&&borrowed()(&v)==42?42:1;}'},
 {'name': 'shared-native-static',
  'source': '(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) (defstruct Value [(x '
            'i64) (y i64)]) (defn sum [(v Value)] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ '
            '(load cell) 1)) (+ (+ (.x v) (.y v)) (load cell)))) (export-c answer borrowed direct) (defn '
            'answer [] (-> (fnptr (cc/C) [Value] i64)) (p/fnptr-of sum)) (defn borrowed [] (-> (fnptr (cc/C) '
            '[(ref Value)] i64)) (p/fnptr-of sum)) (defn direct [] (-> i64) (sum (Value :x 20 :y 20)))',
  'c': '#include <stdint.h>\n'
       'typedef struct{int64_t x,y;} Value;typedef int64_t(*ValueFn)(Value);typedef '
       'int64_t(*RefFn)(Value*);extern ValueFn answer(void);extern RefFn borrowed(void);extern int64_t '
       'direct(void);int main(void){Value v={20,20};return '
       'answer()(v)==41&&borrowed()(&v)==42&&direct()==43?42:1;}'}]
rows=[]
expected=dict(build=dict(exit=0,stdout='wrote out.o\n',stderr=''),link=dict(exit=0,stdout='',stderr=''),run=dict(exit=42,stdout='',stderr=''))
with tempfile.TemporaryDirectory(prefix='c-function-pointers-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);(folder/'caller.c').write_text(c['c']);z={}
   for phase,argv in [('build',[str(binary.resolve()),'emit-obj','main.coil','-o','out.o']),('link',['cc','caller.c','out.o','-o','program']),('run',[str(folder/'program')])]:
    q=subprocess.run(argv,cwd=folder,env=E,capture_output=True,text=True,timeout=120);z[phase]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
    if phase!='run' and q.returncode:break
   row[label]=z
  row['matches']=row['candidate']==expected;rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row['matches'],flush=True)
  assert row['reference']==expected,('original contract',row)
failed=[x['case'] for x in rows if not x['matches']]
print(len(rows),'function-pointer cases;',len(rows)-len(failed),'passing;',len(failed),'remaining:',failed)
if not a.observe:assert not failed,('rewrite compatibility gaps',failed)
