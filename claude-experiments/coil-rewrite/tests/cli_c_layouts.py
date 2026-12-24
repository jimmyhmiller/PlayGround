"""Checked C headers, declarator validity, native linkage and public CLI phase effects."""
from pathlib import Path
import argparse,json,os,subprocess
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'packed-mixed',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Packed) [(x i8) '
            '(y i64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> Value) '
            '(Value :x (+ (.x v) 1) :y (+ (.y v) 2))) (defn size_value [] (-> i64) (sizeof Value)) '
            '(defn alignment [] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((packed)){int8_t x;int64_t y;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={20,19};Value out=answer(input);return (int)(out.x+out.y);}'},
 {'name': 'packed-floats',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Packed) [(x '
            'f64) (y f64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> '
            'Value) (Value :x (+ (.x v) 1.0) :y (+ (.y v) 2.0))) (defn size_value [] (-> i64) '
            '(sizeof Value)) (defn alignment [] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((packed)){double x,y;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={20,19};Value out=answer(input);return (int)(out.x+out.y);}'},
 {'name': 'aligned16-integer',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Align 16) [(x '
            'i64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> Value) '
            '(Value :x (+ (.x v) 1))) (defn size_value [] (-> i64) (sizeof Value)) (defn alignment '
            '[] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((aligned(16))){int64_t x;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={41};Value out=answer(input);return (int)(out.x);}'},
 {'name': 'aligned64-integer',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Align 64) [(x '
            'i64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> Value) '
            '(Value :x (+ (.x v) 1))) (defn size_value [] (-> i64) (sizeof Value)) (defn alignment '
            '[] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((aligned(64))){int64_t x;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={41};Value out=answer(input);return (int)(out.x);}'},
 {'name': 'aligned16-float',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Align 16) [(x '
            'f64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> Value) '
            '(Value :x (+ (.x v) 1.0))) (defn size_value [] (-> i64) (sizeof Value)) (defn '
            'alignment [] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((aligned(16))){double x;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={41};Value out=answer(input);return (int)(out.x);}',
  'original-bug': 'c-abi-aligned-float-padding-hfa'},
 {'name': 'aligned32-floats',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Value :layout (l/Align 32) [(x '
            'f64) (y f64)]) (export-c answer size_value alignment) (defn answer [(v Value)] (-> '
            'Value) (Value :x (+ (.x v) 1.0) :y (+ (.y v) 2.0))) (defn size_value [] (-> i64) '
            '(sizeof Value)) (defn alignment [] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((aligned(32))){double x,y;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={20,19};Value out=answer(input);return (int)(out.x+out.y);}',
  'original-bug': 'c-abi-aligned-float-padding-hfa'},
 {'name': 'nested-aligned-floats',
  'source': '(module app) (import "coil.layout" :as l) (defstruct Leaf :layout (l/Align 16) [(x '
            'f64)]) (defstruct Value [(inner Leaf) (y f64)]) (export-c answer size_value '
            'alignment) (defn answer [(v Value)] (-> Value) (Value :inner (Leaf :x (+ (.x (.inner '
            'v)) 1.0)) :y (+ (.y v) 1.0))) (defn size_value [] (-> i64) (sizeof Value)) (defn '
            'alignment [] (-> i64) (alignof Value))',
  'c': '#include <stdint.h>\n'
       'typedef struct __attribute__((aligned(16))){double x;} Leaf; typedef struct{Leaf '
       'inner;double y;} Value;\n'
       'extern Value answer(Value);extern int64_t size_value(void),alignment(void);int '
       'main(void){if(size_value()!=sizeof(Value)||alignment()!=_Alignof(Value)) return 2; Value '
       'input={{20},20};Value out=answer(input);return (int)(out.inner.x+out.y);}',
  'original-bug': 'c-abi-aligned-float-padding-hfa'},
 {'name': 'word-padded-integer-array-sum',
  'source': '(module app) (extern printf [(ptr i8) ...] (-> i32)) (defstruct Payload [(bytes '
            '(array u24 100))]) (defsum Choice (Empty) (Full [(value Payload)])) (defn main [] (-> '
            'i64) (let [a (: [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 '
            '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 '
            '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 42] (array u24 100))] (let [v (Full '
            '(Payload :bytes a))] (printf c"%lld %lld %lld %lld\\n" (sizeof Payload) (alignof '
            'Payload) (sizeof Choice) (alignof Choice)) (match v (Full [p] (cast i64 (get (.bytes '
            'p) 99))) (_ 1)))))',
  'stdout': '400 4 408 8\n'}]

root=a.output.parent/(a.output.stem+'-cases');root.mkdir(exist_ok=False);rows=[]
def invoke(args,folder):
 q=subprocess.run(args,cwd=folder,env=E,capture_output=True,text=True)
 return dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
for c in cases:
 if a.name and not c['name'].startswith(a.name):continue
 row=dict(case=c['name'],source=c['source'],original_bug=c.get('original-bug'))
 for label,path in [('reference',a.reference),('candidate',a.candidate)]:
  folder=(root/c['name']/label).resolve();folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);binary=str(path.resolve())
  if 'c' in c:
   (folder/'caller.c').write_text(c['c']);z=dict(build=invoke([binary,'emit-obj','main.coil','-O2','-o','out.o'],folder))
   if z['build']['exit']==0:
    z['link']=invoke(['cc','caller.c','out.o','-o','program'],folder)
    if z['link']['exit']==0:z['run']=invoke([str(folder/'program')],folder)
  else:
   z=dict(build=invoke([binary,'build','main.coil','-O2','--quiet','-o','program'],folder))
   if z['build']['exit']==0:z['run']=invoke([str(folder/'program')],folder)
  row[label]=z
 ref,got=row['reference'],row['candidate'];same=got.get('run',{}).get('exit')==42 and got['run']['stdout']==c.get('stdout','')
 same=same and ref['build']['exit']==0 and (ref.get('run',{}).get('exit')==42 or (c.get('original-bug') and ref.get('run',{}).get('exit') in [0,41]))
 row['matches']=bool(same);rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],same,flush=True)
 if not a.observe:assert same,row
print(len(rows),'layout/call cases;',sum(x['matches'] for x in rows),'passing')
