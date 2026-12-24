"""Native export and function-pointer ABI contracts across independent compiler products."""
from pathlib import Path
import os,json,subprocess,re,argparse
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--observe',action='store_true');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[]
def add(name,sourcecc,publiccc,defs,params,result,body,foreign,args,read):
 source='(module defs) (import "coil.cc" :as cc) '+defs+' (export-c [answer :as "pub"]) (defn answer :cc (cc/'+sourcecc+') '+params+' (-> '+result+') '+body+')'
 caller='(module app) (import "coil.cc" :as cc) '+defs+' (extern foreign :as "pub" :cc (cc/'+publiccc+') '+foreign+' (-> '+result+')) (defn main [] (-> i64) '+read.replace('$call','(foreign'+(' '+args if args else '')+')')+')'
 cases.append(dict(name=name,source=source,caller=caller,publiccc=publiccc))
for cc in ['C','Fast','Tail','SwiftTail']:
 add(cc.lower()+'-byte',cc,cc,'','[(x i8)]','i8','x','[i8]','(: -42 i8)','(if (= $call (: -42 i8)) 42 1)')
add('fast-byte-constant','Fast','Fast','','[]','i8','-42','[]','','(if (= $call (: -42 i8)) 42 1)')
add('fast-register-pressure','Fast','Fast','','['+' '.join('(x'+str(i)+' i64)' for i in range(9))+']','i64','(+ (+ (+ (+ (+ (+ (+ (+ x0 x1) x2) x3) x4) x5) x6) x7) x8)','['+' '.join(['i64']*9)+']','1 1 1 1 1 1 1 1 34','$call')
pair='(defstruct Value [(x i64) (y i64)])';large='(defstruct Value [(x i64) (y i64) (z i64)])';floats='(defstruct Value [(x f64) (y f64)])'
add('fast-pair-result','Fast','Fast',pair,'[]','Value','(Value :x 20 :y 22)','[]','','(let [v $call] (+ (.x v) (.y v)))')
add('fast-large-result','Fast','Fast',large,'[]','Value','(Value :x 10 :y 12 :z 20)','[]','','(let [v $call] (+ (+ (.x v) (.y v)) (.z v)))')
add('fast-float-result','Fast','Fast',floats,'[]','Value','(Value :x 20.0 :y 22.0)','[]','','(let [v $call] (cast i64 (+ (.x v) (.y v))))')
add('fast-aggregate-parameter','Fast','C',pair,'[(v Value)]','i64','(+ (.x v) (.y v))','[Value]','(Value :x 20 :y 22)','$call')
add('fast-aggregate-and-byte','Fast','C',pair,'[(v Value) (x i8)]','i64','(+ (+ (.x v) (.y v)) (cast i64 x))','[Value i8]','(Value :x 40 :y 44) (: -42 i8)','$call')
add('fast-large-both','Fast','C',large,'[(v Value)]','Value','(Value :x (+ (.x v) 1) :y (.y v) :z (.z v))','[Value]','(Value :x 9 :y 12 :z 20)','(let [v $call] (+ (+ (.x v) (.y v)) (.z v)))')
# Native pointer results use the source convention with the public aggregate ABI.
for cc in ['Fast','Tail','SwiftTail']:
 for kind,defs,value,read in [('pair',pair,'(Value :x 20 :y 22)','(+ (.x v) (.y v))'),('large',large,'(Value :x 10 :y 12 :z 20)','(+ (+ (.x v) (.y v)) (.z v))')]:
  pointer='(fnptr (cc/'+cc+') [] Value)'
  source='(module defs) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+defs+' (defn make :cc (cc/'+cc+') [] (-> Value) '+value+') (export-c [getter :as "pub"]) (defn getter [] (-> '+pointer+') (p/fnptr-of make))'
  caller='(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+defs+' (extern getter :as "pub" [] (-> '+pointer+')) (defn main [] (-> i64) (let [f (getter) v (p/call-ptr f)] '+read+'))'
  cases.append(dict(name=cc.lower()+'-pointer-'+kind+'-result',source=source,caller=caller,publiccc='C'))
for cc in ['Fast','Tail','SwiftTail']:
 pointer='(fnptr (cc/'+cc+') [(ref Value)] Value)'
 source='(module defs) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+large+' (defn make :cc (cc/'+cc+') [(v Value)] (-> Value) (Value :x (+ (.x v) 1) :y (.y v) :z (.z v))) (export-c [getter :as "pub"]) (defn getter [] (-> '+pointer+') (p/fnptr-of make))'
 caller='(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+large+' (extern getter :as "pub" [] (-> '+pointer+')) (defn main [] (-> i64) (let [f (getter) input (Value :x 9 :y 12 :z 20) v (p/call-ptr f input)] (if (= (.x input) 9) (+ (+ (.x v) (.y v)) (.z v)) 1)))'
 cases.append(dict(name=cc.lower()+'-pointer-borrow-and-result',source=source,caller=caller,publiccc='C'))
 pointer='(fnptr (cc/'+cc+') [] Value)'
 source='(module defs) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+large+' (extern foreign :as "impl" :cc (cc/'+cc+') [] (-> Value)) (defn make :cc (cc/'+cc+') [] (-> Value) (Value :x 10 :y 12 :z 20)) (export-c [make :as "impl"] [getter :as "pub"]) (defn getter [] (-> '+pointer+') (p/fnptr-of foreign))'
 caller='(module app) (import "coil.primitive" :as p) (import "coil.cc" :as cc) '+large+' (extern getter :as "pub" [] (-> '+pointer+')) (defn main [] (-> i64) (let [f (getter) v (p/call-ptr f)] (+ (+ (.x v) (.y v)) (.z v))))'
 cases.append(dict(name=cc.lower()+'-foreign-pointer-result',source=source,caller=caller,publiccc='C'))
 source='(module defs) (import "coil.cc" :as cc) (extern foreign :as "pub" :cc (cc/'+cc+') [] (-> i64)) (export-c [answer :as "pub"] [bridge :as "entry"]) (defn answer :cc (cc/'+cc+') [] (-> i64) 42) (defn bridge [] (-> i64) (foreign))'
 caller='(module app) (extern bridge :as "entry" [] (-> i64)) (defn main [] (-> i64) (bridge))'
 cases.append(dict(name=cc.lower()+'-same-module-declaration',source=source,caller=caller,publiccc=cc))
# Kept outside temporary directories so the source/C-independent contracts survive.
(a.output.parent/(a.output.stem+'-fixtures.json')).write_text(json.dumps(cases,indent=2)+'\n')
root=a.output.parent/(a.output.stem+'-cases');root.mkdir(exist_ok=False);rows=[]
for c in cases:
 row=dict(case=c['name'],publiccc=c['publiccc'],libraries={},callers={})
 for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
  folder=(root/c['name']/label).resolve();folder.mkdir(parents=True);(folder/'definition.coil').write_text(c['source']);(folder/'caller.coil').write_text(c['caller']);binary=binary.resolve();z={}
  q=subprocess.run([str(binary),'emit-ir','definition.coil'],cwd=folder,env=E,capture_output=True,text=True);(folder/'out.ll').write_text(q.stdout)
  lines=[x for x in q.stdout.splitlines() if x.startswith('define ') and re.search(r'@(?:"pub"|pub)\(',x)]
  cc={'C':'','Fast':'fastcc','Tail':'tailcc','SwiftTail':'swifttailcc'}[c['publiccc']]
  z['ir']=dict(exit=q.returncode,stderr=q.stderr,public=lines,convention_matches=q.returncode==0 and len(lines)==1 and (bool(re.search(r'\b'+cc+r'\b',lines[0])) if cc else not re.search(r'\b(?:fastcc|tailcc|swifttailcc|coldcc)\b',lines[0])))
  q=subprocess.run([str(binary),'emit-obj','definition.coil','-O2','-o','out.o'],cwd=folder,env=E,capture_output=True,text=True);z['build']=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
  row['libraries'][label]=z
 for object_label in ['reference','candidate']:
  if row['libraries'][object_label]['build']['exit']:continue
  obj=(root/c['name']/object_label/'out.o').resolve()
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   folder=(root/c['name']/label).resolve();program=folder/('program-'+object_label);z={}
   q=subprocess.run([str(binary.resolve()),'build','caller.coil','-O2','--quiet','-o',str(program),'--link-flag',str(obj)],cwd=folder,env=E,capture_output=True,text=True);z['build']=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
   if q.returncode==0:
    q=subprocess.run([str(program)],cwd=folder,env=E,capture_output=True,text=True);z['run']=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
   row['callers'][object_label+'-object/'+label+'-caller']=z
 rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n')
 reference=row['callers'].get('reference-object/reference-caller',{});passed=all(row['libraries'][k]['ir']['convention_matches'] and row['libraries'][k]['build']['exit']==0 for k in ['reference','candidate']) and len(row['callers'])==4 and all(x.get('run',{}).get('exit')==42 for x in row['callers'].values())
 print(c['name'],reference.get('build',{}).get('exit'),reference.get('run',{}).get('exit'),'all combinations',passed,flush=True)
 if not a.observe:assert passed,row
