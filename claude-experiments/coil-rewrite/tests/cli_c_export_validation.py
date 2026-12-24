"""Source C-export contracts, including explicit unresolved interposer cases."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for key in ['reference','candidate','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'bad-c-name',
  'source': '(module app) (export-c [answer :as "bad-name"]) (defn answer [] (-> i64) 42)',
  'status': 1},
 {'name': 'digit-c-name',
  'source': '(module app) (export-c [answer :as "1answer"]) (defn answer [] (-> i64) 42)',
  'status': 1},
 {'name': 'dash-default', 'source': '(module app) (export-c my-answer) (defn my-answer [] (-> i64) 42)', 'status': 0},
 {'name': 'code-param', 'source': '(module app) (export-c answer) (defn answer [(x Code)] (-> i64) 42)', 'status': 1},
 {'name': 'code-result', 'source': "(module app) (export-c answer) (defn answer [] (-> Code) 'x)", 'status': 1},
 {'name': 'slice-param',
  'source': '(module app) (export-c answer) (defn answer [(x (slice u8))] (-> i64) 42)',
  'status': 1},
 {'name': 'slice-result', 'source': '(module app) (export-c answer) (defn answer [] (-> (slice u8)) "x")', 'status': 1},
 {'name': 'ref-param',
  'source': '(module app) (export-c answer) (defn answer [(x (ref i64))] (-> i64) (load x))',
  'status': 1},
 {'name': 'sum-param',
  'source': '(module app) (export-c answer) (defsum Value (Yes [(x i64)])) (defn answer [(x Value)] (-> i64) 42)',
  'status': 1},
 {'name': 'generic-param',
  'source': '(module app) (export-c answer) (defstruct Box [T] [(value T)]) (defn answer [(x (Box i64))] (-> i64) 42)',
  'status': 1},
 {'name': 'generic-result',
  'source': '(module app) (export-c answer) (defstruct Box [T] [(value T)]) (defn answer [] (-> (Box i64)) (Box :value '
            '42))',
  'status': 0},
 {'name': 'never-result',
  'source': '(module app) (export-c answer) (extern abort [] (-> never)) (defn answer [] (-> never) (abort))',
  'status': 1},
 {'name': 'sret-collision',
  'source': '(module app) (defstruct Value [(x i64) (y i64) (z i64)]) (extern wrong :as "pub" [(ptr i64)] (-> void)) '
            '(export-c [answer :as "pub"]) (defn answer [] (-> Value) (Value :x 10 :y 12 :z 20))',
  'status': 1},
 {'name': 'scalar-interposer',
  'source': '(module app) (extern wrong :as "pub" [] (-> i64)) (export-c [answer :as "pub"] invoke) (defn answer [] '
            '(-> i64) 42) (defn invoke [] (-> i64) (wrong))',
  'status': 0},
 {'name': 'width-interposer',
  'source': '(module app) (extern wrong :as "pub" [] (-> i32)) (export-c [answer :as "pub"] invoke) (defn answer [] '
            '(-> i64) 42) (defn invoke [] (-> i64) (cast i64 (wrong)))',
  'status': 0},
 {'name': 'return-interposer',
  'source': '(module app) (defstruct Value [(x i64) (y i64) (z i64)]) (extern wrong :as "pub" [] (-> Value)) (export-c '
            '[answer :as "pub"] invoke) (defn answer [] (-> Value) (Value :x 10 :y 12 :z 20)) (defn invoke [] (-> i64) '
            '(let [v (wrong)] (+ (+ (.x v) (.y v)) (.z v))))',
  'status': 0}]
rows=[]
with tempfile.TemporaryDirectory(prefix='c-export-validation-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  row=dict(case=c['name'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=Path(temp)/c['name']/label;folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source']);z={}
   for command in ['check','emit-obj']:
    q=subprocess.run([str(binary.resolve()),command,'main.coil'],cwd=folder,env=E,capture_output=True,text=True,timeout=120)
    z[command]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
   row[label]=z
  row['status-matches']=all(row['candidate'][c]['exit']==row['reference'][c]['exit'] for c in ['check','emit-obj'])
  row['exact']=row['candidate']==row['reference'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],row['status-matches'],row['exact'],flush=True)
  assert all(z['exit']==c['status'] for z in row['reference'].values()),('original contract',row)
  if not a.observe:assert row['status-matches'],('rewrite status contract',row)
print(len(rows),'validation cases;',sum(x['status-matches'] for x in rows),'status matches;',sum(x['exact'] for x in rows),'exact')
