"""Annotation effects belong to real metaprogram-closure and target checks."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
base='(module app) (import "coil.primitive" :as p) (extern puts [(ptr i8)] (-> i32)) (defannotation :flag bool) (defn mark [(label (ptr i8))] (-> bool) (puts label) true) '
cases=[]
def add(name,source,stdout,expression='42',status=42):cases.append(dict(name=name,files={'main.coil':base+source+' (defn main [] (-> i64) '+expression+ ')'},argv=['run','main.coil'],exit=status,stdout=stdout))
add('unused-Code-helper','(defn helper :flag (mark c"annotation") [(c Code)] (-> Code) (if false (mark c"dead") true) c)','annotation\n'*2)
add('unused-native-helper','(defn helper :flag (mark c"annotation") [] (-> i64) (if false (mark c"dead") true) 42)','annotation\n')
add('native-dependency-in-Code-closure','(defn dependency :flag (mark c"dependency") [] (-> bool) (if false (mark c"dead") true) true) (defn helper :flag (mark c"helper") [(c Code)] (-> Code) (if false (dependency) true) c)','dependency\nhelper\n'*2)
add('unrelated-native-annotation-stays-in-target','(defn unrelated :flag (mark c"native") [] (-> i64) 1) (defn helper :flag (mark c"helper") [(c Code)] (-> Code) (if false (mark c"dead") true) c)','helper\nnative\nhelper\n')
add('nominal-annotation-in-closure','(defstruct Record :flag true [(value i64)]) (defn helper [(c Code)] (-> Code) c)','')
add('nominal-annotation-natural-layout','(defstruct Record :flag true [(value i64)])','',expression='(sizeof Record)',status=8)
add('generic-nominal-annotation-layout','(defstruct Box :flag true [T] [(value T)])','',expression='(sizeof (Box i64))',status=8)
for name,options in [('metadata-before-bit-layout',':flag true :layout (layout/Bits)'),('metadata-after-bit-layout',':layout (layout/Bits) :flag true :backing u16')]:
 add(name,'(import "coil.layout" :as layout) (defstruct Record '+options+' [(low :bits 5) (high :bits 6)])','',expression='(sizeof Record)',status=2)
manifest='[package]\nname="app"\nentry="src/main.coil"\nsource-roots=["src"]\n[readers]\n".guest"="rd"\n[modules]\n"app.data"="src/data.guest"\n"app.more"="src/more.guest"\n'
provider='(module rd) (import "coil.primitive" :as p) (reader-provider "rd" read-source) (extern puts [(ptr i8)] (-> i32)) (defannotation :flag bool) (defn mark [] (-> bool) (puts c"annotation") true) (defn read-source :flag (mark) [(context Code)] (-> Code) (if false (mark) true) (puts c"reader") `(do (const ~(p/datum->syntax context "answer") 1)))'
cases.append(dict(name='reader-entry-belongs-to-Read-phase',files={'Coil.toml':manifest,'src/main.coil':'(module app.main) (import "app.data" :as d) (import "app.more" :as m) (defn main [] (-> i64) (+ d/answer m/answer))','src/rd.coil':provider,'src/data.guest':'one','src/more.guest':'two'},argv=['run'],exit=2,stdout='annotation\nreader\nreader\nannotation\nannotation\n'))
cases.append(dict(name='configured-unused-reader-still-checks-setup',files={'Coil.toml':manifest,'src/main.coil':'(module app.main) (defn main [] (-> i64) 42)','src/rd.coil':provider,'src/data.guest':'one','src/more.guest':'two'},argv=['run'],exit=42,stdout='annotation\n'*3))
for name,registration in [('default-transform','(transform pass)'),('before-transform','(transform pass :phase (phase/BeforeExpand))'),('after-transform','(transform pass :phase (phase/AfterExpand))'),('checker','(checker pass)')]:
 add('registered-'+name,'(import "coil.phase" :as phase) (defn pass :flag (mark c"annotation") [(program Code)] (-> Code) (if false (mark c"dead") true) program) '+registration,'annotation\n'*2)
direct_base='(module app) (import "coil.primitive" :as p) (extern puts [(ptr i8)] (-> i32)) (defannotation :flag bool) (defn mark [] (-> bool) (puts c"annotation") true) '
for name,body,stdout in [('identity','program','((stdin hello))\nannotation\nannotation\n'),('conditional','(if (= (p/code-count program) 1) `(do (generated (const answer 42))) program)','(module generated)\n(const answer 42)\nannotation\nannotation\n')]:
 source=direct_base+'(defn entry :flag (mark) [(program Code)] (-> Code) (if false (mark) true) '+body+') (transform entry)'
 cases.append(dict(name='direct-registered-'+name,files={'main.coil':source},argv=['run','main.coil'],stdin='hello',exit=0,stdout=stdout))
removing=direct_base+'(defn entry :flag (mark) [(program Code)] (-> Code) (if false (mark) true) `(do (generated (const answer 42)))) (transform entry)'
cases.append(dict(name='direct-removal-does-not-evaluate-provisional-metadata',files={'main.coil':removing},argv=['run','main.coil'],stdin='',exit=1,stdout='annotation\n',stderr="error: registered metaprogram 'entry' was not found as a unique Code-signed function\n"))
# Distinct labels prove phase ordering as well as the total number of effects.
for name,phase,body,stdout in [
 ('default','', 'program','callback\npass\npass\ncallback\ntarget\n'),
 ('before',' :phase (phase/BeforeExpand)','program','callback\npass\npass\ncallback\ntarget\n'),
 ('after',' :phase (phase/AfterExpand)','program','callback\npass\ncallback\ntarget\n'),
 ('remove-target','', '`(do (app (defn* ~(p/syntax->datum `main) [] (-> i64) 42)))','callback\npass\npass\n'),
]:
 source=base+'(import "coil.phase" :as phase) (defn pass :flag (mark c"callback") [(program Code)] (-> Code) (if false (mark c"dead") true) (puts c"pass") '+body+') (transform pass'+phase+') (defn main :flag (mark c"target") [] (-> i64) 42)'
 cases.append(dict(name='callback-target-order-'+name,files={'main.coil':source},argv=['run','main.coil'],exit=42,stdout=stdout))
 cases.append(dict(name='callback-target-loop-order-'+name,files={'main.coil':source.replace('(puts c"pass")','(for i (range 0 1) (puts c"pass"))')},argv=['run','main.coil'],exit=42,stdout=stdout))
constant_annotation=direct_base+'(const FLAG (mark)) (defn entry :flag FLAG [(program Code)] (-> Code) (if false (mark) true) program) (transform entry)'
cases.append(dict(name='direct-annotation-constant-is-not-replayed-by-native-validation',files={'main.coil':constant_annotation},argv=['run','main.coil'],stdin='hello',exit=0,stdout='((stdin hello))\nannotation\nannotation\n'))
# Executing checked bodies must not create another authored-use snapshot.
body_base='(module app) (extern puts [(ptr i8)] (-> i32)) (defn mark [(label (ptr i8))] (-> bool) (puts label) true) (const ANN (mark c"annotation")) (const BODY (mark c"body")) (defannotation :flag bool) '
for name,annotation,stdout in [('body-only','','((stdin hello))\nbody\nbody\n'),('annotation-and-body',':flag ANN','((stdin hello))\nannotation\nbody\nannotation\nbody\n')]:
 source=body_base+'(defn entry '+annotation+' [(program Code)] (-> Code) (if BODY program program)) (transform entry)'
 cases.append(dict(name='direct-checked-constant-'+name,files={'main.coil':source},argv=['run','main.coil'],stdin='hello',exit=0,stdout=stdout))
step='(defn compute [] (-> i64) (let [cell (p/alloc-static i64)] (store! cell (+ (load cell) 1)) (load cell))) '
for name,identity,expression in [('direct','','`(values ~VALUE ~VALUE)'),('generic','(defn identity [T] [(x T)] (-> T) x) ','`(values ~(identity [i64] VALUE) ~(identity [i64] VALUE))')]:
 source='(module app) (import "coil.primitive" :as p) '+step+'(const VALUE (compute)) '+identity+'(defn main [(program Code)] (-> Code) '+expression+')'
 cases.append(dict(name='direct-checked-constant-occurrences-'+name,files={'main.coil':source},argv=['run','main.coil'],stdin='hello',exit=0,stdout='(values 1 1)\n'))
for name,body in [('single','(choose [Code] program)'),('two-calls','(choose [Code] (choose [Code] program))')]:
 source='(module app) (extern puts [(ptr i8)] (-> i32)) (defn mark [] (-> bool) (puts c"generic-body") true) (const VALUE (mark)) (defn choose [T] [(x T)] (-> T) (if VALUE x x)) (defn entry [(program Code)] (-> Code) '+body+') (transform entry)'
 cases.append(dict(name='direct-checked-generic-body-'+name,files={'main.coil':source},argv=['run','main.coil'],stdin='hello',exit=0,stdout='((stdin hello))\ngeneric-body\ngeneric-body\n'))
rows=[]
with tempfile.TemporaryDirectory(prefix='annotation-phases-',dir=a.output.parent.resolve()) as temp:
 for c in cases:
  if a.name and not c['name'].startswith(a.name):continue
  folder=Path(temp)/c['name'];folder.mkdir();row=dict(case=c['name'])
  for name,source in c['files'].items():
   f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(source)
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   q=subprocess.run([str(binary.resolve()),*c['argv']],cwd=folder,env=E,input=c.get('stdin',''),capture_output=True,text=True,timeout=120)
   row[label]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(folder),'<case>'))
  expected=dict(exit=c['exit'],stdout=c['stdout'],stderr=c.get('stderr',''))
  row['exact']=row['candidate']==row['reference'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
  assert row['reference']==expected,('original contract',row,expected)
  if not a.observe:assert row['candidate']==expected,('rewrite contract',row,expected)
print(len(rows),'annotation phase cases;',sum(x['exact'] for x in rows),'exact')
