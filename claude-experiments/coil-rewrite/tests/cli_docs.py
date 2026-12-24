"""Reference documentation reads syntax and comments without executing a program."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for name in ['reference','candidate','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E['PATH']='/opt/homebrew/opt/llvm/bin:'+E['PATH']
source=''';;; The sample module.
;;; Second line with Unicode: λ.
(module sample)

;;; Documented function.
;;; Includes a SEARCHABLE word.
(defn example :flag true [T] [(x T)] (-> T)
  (this-must-never-execute x))
(defn undocumented [] (-> i64) 42)
;;;; Banner documentation.
(defstruct Point [(x i64) (y i64)])
;;; A sum.
(defsum Choice (Left) (Right [(value i64)]))
;;; Trait documentation.
(deftrait Trait [Self] (method [(self Self)] (-> i64)))
;;; An alias convention.
(defcc CC ())
;;; A primitive.
(defprimitive plus :iadd)
;;; A constant.
(const answer 42)
;;; An external.
(extern foreign [i64] (-> i64))
;;; This is separated.

(defn separated [] (-> i64) 0)
; Ordinary comment.
(defn ordinary [] (-> i64) 0)
;;; Ignored definition kind.
(def mutable 7)
'''
cases=[]
def add(name,args,files=None):cases.append(dict(name=name,args=args,files=files or {'sample.coil':source}))
for command in ['doc','namespace']:
 add(command+'-all',[command,'sample.coil'])
 add(command+'-missing',[command,'missing.coil'])
 add(command+'-empty',[command,'empty.coil'],{'empty.coil':''})
 add(command+'-no-docs',[command,'plain.coil'],{'plain.coil':'(module plain) (defn f [] (-> i64) 42)'})
 add(command+'-module-only',[command,'module.coil'],{'module.coil':';;; Only a module.\n(module plain)'})
 add(command+'-headerless',[command,'headerless.coil'],{'headerless.coil':';;; Only a function.\n(defn f [] (-> i64) 42)'})
 add(command+'-CRLF',[command,'sample.coil'],{'sample.coil':source.replace('\n','\r\n')})
 add(command+'-parse-error',[command,'bad.coil'],{'bad.coil':'(module broken)\n(defn missing [)'})
 add(command+'-string-error',[command,'bad.coil'],{'bad.coil':'(module broken)\n(const x "unterminated)'})
 for target in ['coil.core','coil.arraylist','coil.primitive','coil.compiler.stdlib_manifest']:
  add(command+'-bundled-'+target,[command,target])
for exact in ['example','undocumented','Point','missing','']:
 add('exact-'+exact,['namespace','sample.coil','--name',exact])
for query in ['SEARCHABLE','fn','POINT','(-> T))','λ','missing','']:
 add('search-'+query,['namespace','sample.coil','--search',query])
add('search-limit',['namespace','many.coil','--search','item'],{'many.coil':'(module many)\n'+''.join('(defn item'+str(i)+' [] (-> i64) '+str(i)+')\n' for i in range(25))})
for args in [['doc'],['doc','--'],['doc','--profile','ignored','sample.coil'],['namespace'],['namespace','sample.coil','extra'],['namespace','sample.coil','--name']]:add('arguments-'+repr(args),args)
add('namespaces',['namespaces'])
rows=[]
with tempfile.TemporaryDirectory(prefix='cli-docs-') as temporary:
 root=Path(temporary).resolve()
 for case in cases:
  cwd=root/str(len(rows));cwd.mkdir()
  for name,text in case['files'].items():(cwd/name).write_bytes(text.encode())
  def state():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in cwd.iterdir() if p.is_file()}
  before=state();row=dict(case=case['name'],argv=case['args'])
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   q=subprocess.run([str(binary.resolve()),*case['args']],cwd=cwd,env=E,capture_output=True,text=True,timeout=30)
   row[label]=dict(exit=q.returncode,stdout=q.stdout.replace(str(cwd),'<cwd>'),stderr=q.stderr.replace(str(cwd),'<cwd>'))
   assert before==state(),('documentation changed inputs',row)
  row['exact']=row['reference']==row['candidate'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],row['exact'],flush=True)
  assert row['exact'],row
print(len(rows),'exact documentation contracts')
