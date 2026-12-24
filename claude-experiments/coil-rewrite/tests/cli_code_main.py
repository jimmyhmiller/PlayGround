"""Public Code-signed main contracts, compared with the pinned compiler."""
from pathlib import Path
import argparse, json, os, subprocess, tempfile
parser=argparse.ArgumentParser()
for key in ['reference','candidate','output']:parser.add_argument('--'+key,type=Path,required=True)
parser.add_argument('--name',default='')
parser.add_argument('--observe',action='store_true',help='Record unresolved compatibility differences without accepting them.')
args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+env['PATH'])
prefix='(module runner) (import "coil.primitive" :as p) '
cases=[]
def case(name,body,inputs=(),stdin='',files=None,flags=()):
 cases.append(dict(name=name,source=prefix+body,inputs=inputs,stdin=stdin,files=files or {},flags=flags))
case('generator','(defn main [] (-> Code) `(do (module generated) (defn main [] (-> i64) 42)))')
case('plain-fresh-roundtrip','(defn main [] (-> Code) (let [x (p/fresh-identifier "tmp") y (p/fresh-identifier "tmp")] `(do (module generated) (defn main [] (-> i64) (let [~x 1 ~y 2] (+ ~x ~y))))))')
case('scalar-code','(defn main [] (-> Code) `42)')
case('empty-program','(defn main [] (-> Code) `(do))')
case('identity-stdin','(defn main [(input Code)] (-> Code) input)',stdin='(inc 41) 7\n')
case('identity-dash','(defn main [(input Code)] (-> Code) input)',inputs=('-',),stdin='(inc 41)\n')
case('stdin-empty','(defn main [(input Code)] (-> Code) input)')
case('stdin-parse-error','(defn main [(input Code)] (-> Code) input)',stdin='(')
case('two-fragments','(defn main [(x Code) (y Code)] (-> Code) `(counts ~(p/code-count x) ~(p/code-count y)))',inputs=('one.coil','two.coil'),files={'one.coil':'(unresolved a) 7','two.coil':'3'})
case('two-fragments-dash','(defn main [(x Code) (y Code)] (-> Code) `(counts ~(p/code-count x) ~(p/code-count y)))',inputs=('one.coil','-'),stdin='x y z',files={'one.coil':'(unresolved a)'})
case('two-missing-input','(defn main [(x Code) (y Code)] (-> Code) x)',inputs=('one.coil',),files={'one.coil':'42'})
case('two-extra-input','(defn main [(x Code) (y Code)] (-> Code) x)',inputs=('one.coil','two.coil','three.coil'),files={'one.coil':'42','two.coil':'43','three.coil':'44'})
case('generator-extra-input','(defn main [] (-> Code) `42)',inputs=('one.coil',),files={'one.coil':'42'})
case('fragment-missing-file','(defn main [(x Code) (y Code)] (-> Code) x)',inputs=('missing.coil','two.coil'),files={'two.coil':'42'})
case('helper-tower','(defn helper [(input Code)] (-> Code) `(wrapped ~input)) (defn main [(input Code)] (-> Code) (helper input))',stdin='hello')
case('loaded-program','(defn main [(input Code)] (-> Code) input)',inputs=('target.coil',),files={'target.coil':'(module target) (defn main [] (-> i64) 42)'})
case('loaded-program-error','(defn main [(input Code)] (-> Code) input)',inputs=('target.coil',),files={'target.coil':'(module target) (defn main [] (-> i64) unknown)'})
case('normal-main','(defn main [] (-> i64) 42)')
case('mixed-parameter','(defn main [(input Code) (number i64)] (-> Code) input)',inputs=('one.coil','two.coil'),files={'one.coil':'42','two.coil':'43'})
case('non-code-result','(defn main [(input Code)] (-> i64) 42)',stdin='x')
case('variadic-main','(defn main [& (input Code)] (-> Code) input)',stdin='x')
case('nine-parameters','(defn main ['+' '.join('(p'+str(i)+' Code)' for i in range(9))+'] (-> Code) p0)',inputs=tuple('p'+str(i)+'.coil' for i in range(9)),files={'p'+str(i)+'.coil':'42' for i in range(9)})
case('stdin-location','(defn main [(input Code)] (-> Code) (let [node (p/code-nth input 0)] `(at ~(p/code-file node) ~(p/code-line node) ~(p/code-col node))))',stdin='\n  hello')
case('fragment-location','(defn main [(x Code) (y Code)] (-> Code) (let [node (p/code-nth y 0)] `(at ~(p/code-file node) ~(p/code-line node) ~(p/code-col node))))',inputs=('one.coil','two.coil'),files={'one.coil':'42','two.coil':'\n  hello'})
case('raw-query-unknown','(defn main [(input Code)] (-> Code) (match (p/type-of (p/code-nth input 0)) (p/TypeIs [type] type) (p/TypeUnknown [] `unknown)))',stdin='42')
case('warn-stdin','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 0) "runner warning") `done)',stdin='hello')
case('report-stdin','(defn main [(input Code)] (-> Code) (p/report (p/code-nth input 0) "runner error") `done)',stdin='hello')
case('multiple-reports','(defn main [(input Code)] (-> Code) (p/report (p/code-nth input 0) "first error") (p/report (p/code-nth input 1) "second error") `done)',stdin='hello world')
case('raised-error','(defn main [] (-> Code) (p/error "runner stopped"))')
case('run-in-fragments','(defn main [(x Code) (y Code)] (-> Code) `(counts ~(p/code-count x) ~(p/code-count y)))',inputs=('one.coil','two.coil'),files={'inputs/one.coil':'x y','inputs/two.coil':'z'},flags=('--run-in','inputs'))
case('explicit-input-boundary','(defn main [(x Code) (y Code)] (-> Code) `(counts ~(p/code-count x) ~(p/code-count y)))',inputs=('one.coil','two.coil'),files={'one.coil':'x y','two.coil':'z'},flags=('--',))
case('registered-transform-entry','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input)',inputs=('one.coil',),files={'one.coil':'(module app) (defn main [] (-> i64) 1)'})
case('registered-transform-stdin','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input)',stdin='hello unknown')
case('registered-transform-raw','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input)',inputs=('some-file.txt',),files={'some-file.txt':'(unresolved 7)'})
case('registered-transform-two-files','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input)',inputs=('one.coil','two.coil'),files={'one.coil':'(module first) (undefined 1)','two.coil':'(module second) (undefined 2)'})
case('registered-transform-chain','(defn first-pass [(input Code)] (-> Code) input) (defn second-pass [(input Code)] (-> Code) input) (transform first-pass) (transform second-pass)',stdin='hello')
case('registered-transform-duplicates','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input) (transform transform-input)',stdin='hello')
case('registered-transform-once','(defn transform-input [(input Code)] (-> Code) input) (transform-once transform-input)',stdin='hello')
case('registered-checker-entry','(defn inspect-input [(input Code)] (-> Code) `ignored) (checker inspect-input)',stdin='(unknown x)')
case('ordinary-main-with-registration','(defn transform-input [(input Code)] (-> Code) input) (transform transform-input) (defn main [] (-> i64) 42)')
registered_cases={}
for phase in ['BeforeExpand','AfterExpand']:
 for kind in ['transform']:
  label='registered-'+phase.lower()+'-'+kind
  case(label,'(import "coil.phase" :as phase) (defn transform-input [(input Code)] (-> Code) input) ('+kind+' transform-input :phase (phase/'+phase+'))',stdin='hello')
  registered_cases[label]='((stdin hello))\n'
# A do bundle returns individual records. A bare list intentionally remains one
# form; identity-transform cases above cover that distinct public contract.
for count in [1,2]:
 label='registered-source-records-'+str(count)
 case(label,'(import "coil.phase" :as phase) (defn transform-input [(input Code)] (-> Code) (if (< (p/code-count input) 3) `(do ~@input) input)) (transform transform-input :phase (phase/BeforeExpand))',inputs=tuple('input'+str(i)+'.coil' for i in range(count)),files={'input'+str(i)+'.coil':'(module target'+str(i)+') (unknown '+str(i)+')' for i in range(count)})
 registered_cases[label]='\n'.join('(module target'+str(i)+')\n(unknown '+str(i)+')\n' for i in range(count))
case('registered-before-checker','(import "coil.phase" :as phase) (defn inspect-input [(input Code)] (-> Code) `ignored) (checker inspect-input :phase (phase/BeforeExpand))',stdin='(unknown x)')
registered_cases['registered-before-checker']=''
case('registered-before-chain','(import "coil.phase" :as phase) (defn first-pass [(input Code)] (-> Code) input) (defn second-pass [(input Code)] (-> Code) input) (transform first-pass :phase (phase/BeforeExpand)) (transform second-pass :phase (phase/AfterExpand))',stdin='hello')
registered_cases['registered-before-chain']='(((stdin hello)))\n'
for label,body,expected in [
 ('registered-fresh-source','(let [x (p/fresh-identifier "tmp")] `(do (app (defn main [] (-> i64) (let [~x 1] ~x)))))','(module app)\n(defn main [] (-> i64) (let [tmp__1 1] tmp__1))\n'),
 ('registered-collision-source','(let [x (p/fresh-identifier "tmp") y (p/fresh-identifier "tmp")] `(do (app (defn main [] (-> i64) (let [tmp__1 0 ~x 1 ~y 2] (+ ~x ~y))))))','(module app)\n(defn main [] (-> i64) (let [tmp__1 0 tmp__2 1 tmp__3 2] (+ tmp__2 tmp__3)))\n')]:
 case(label,'(import "coil.phase" :as phase) (defn transform-input [(input Code)] (-> Code) (if (= (p/code-count input) 1) '+body+' input)) (transform transform-input :phase (phase/BeforeExpand))',stdin='hello')
 registered_cases[label]=expected
pipeline_cases={}
def pipeline_case(name,source,stdout='',exit=7):
 case(name,source);pipeline_cases[name]=dict(exit=exit,stdout=stdout)
constant_prefix='(extern puts [(ptr i8)] (-> i32)) (defn compute [] (-> i64) (puts c"constant") 7) (const answer (compute)) '
identity='(defn identity [(program Code)] (-> Code) program) '
pipeline_case('native-constant-transform',constant_prefix+identity+'(transform identity) (defn main [] (-> i64) answer)','constant\n')
pipeline_case('native-constant-two-transforms',constant_prefix+identity+'(transform identity) (transform identity) (defn main [] (-> i64) answer)','constant\n')
pipeline_case('native-transform-effect-order',constant_prefix+'(defn inspect [(program Code)] (-> Code) (puts c"transform") program) (transform inspect) (defn main [] (-> i64) answer)','transform\ntransform\nconstant\n')
pipeline_case('native-checker-effect-order',constant_prefix+'(defn inspect [(program Code)] (-> Code) (puts c"checker") program) (checker inspect) (defn main [] (-> i64) answer)','constant\nchecker\n')
for kind in ['transform','checker']:
 pipeline_case('native-'+kind+'-annotation-once','(extern puts [(ptr i8)] (-> i32)) (defannotation :flag bool) (defn mark [] (-> bool) (puts c"annotation") true) '+identity+'('+kind+' identity) (defn main :flag (mark) [] (-> i64) 7)','annotation\n')
replacement='(defn replace [(program Code)] (-> Code) `(do (runner (defn* ~(p/syntax->datum `main) [] (-> i64) 7)))) (transform-once replace) '
pipeline_case('native-transform-once-replacement',replacement+'(defn main [] (-> i64) 42)')
pipeline_case('native-transform-repairs-unresolved-body',replacement+'(defn main [] (-> i64) missing)')
target_query='(defn has-float [(node Code)] (-> bool)\n (or (and (p/code-from-user? node) (match (p/type-of node) (p/TypeIs [type] (p/code-eq type `f64)) (p/TypeUnknown [] false)))\n     (if (p/code-list? node) (scan node 0) false)))\n(defn scan [(node Code) (i i64)] (-> bool)\n (if (< i (p/code-count node)) (or (has-float (p/code-nth node i)) (scan node (+ i 1))) false))\n(defn inspect [(program Code)] (-> Code) (if (has-float program) program (p/error "missing target type")))\n(defn supply [] (-> f64) 1.25)\n'
for kind in ['transform','checker']:
 pipeline_case('native-'+kind+'-target-type',target_query+'('+kind+' inspect) (defn main [] (-> i64) 7)')
pipeline_case('native-rewrite-preserves-annotation','(extern puts [(ptr i8)] (-> i32))\n(defannotation :flag bool) (defn mark [] (-> bool) (puts c"annotation") true)\n(defn has-extra [(program Code) (i i64)] (-> bool)\n (if (< i (p/code-count program))\n  (or (in-record (p/code-nth program i) 1) (has-extra program (+ i 1))) false))\n(defn in-record [(record Code) (i i64)] (-> bool)\n (if (< i (p/code-count record))\n  (let [form (p/code-nth record i)]\n   (or (and (p/code-list? form) (> (p/code-count form) 1) (p/code-eq (p/code-nth form 1) `extra)) (in-record record (+ i 1)))) false))\n(defn rewrite [(program Code)] (-> Code)\n (if (has-extra program 0) program\n  `(do ~@program (runner (defn* ~(p/syntax->datum `extra) [] (-> i64) 17)))))\n(transform rewrite)\n(defn main :flag (mark) [] (-> i64) 7)\n','annotation\n')
partial_repair=target_query.replace('(if (has-float program) program (p/error "missing target type"))','(if (has-float program) `(do (runner (defn* ~(p/syntax->datum `main) [] (-> i64) 7))) (p/error "missing target type"))')
pipeline_case('native-transform-partial-type-repair',partial_repair+'(transform-once inspect) (defn main [] (-> i64) missing)')
semantic = """(defn has-float [(node Code)] (-> bool)
 (or (and (p/code-from-user? node)
          (match (p/type-of node) (p/TypeIs [type] (p/code-eq type `f64)) (p/TypeUnknown [] false)))
     (if (p/code-list? node) (scan node 0) false)))
(defn scan [(node Code) (i i64)] (-> bool)
 (if (< i (p/code-count node)) (or (has-float (p/code-nth node i)) (scan node (+ i 1))) false))
(defn main [(input Code)] (-> Code) (if (has-float input) `found-float `no-float))"""
case('checked-inferred-type',semantic,inputs=('target.coil',),files={'target.coil':'(module target) (defn getf [] (-> f64) 1.25) (defn main [] (-> i64) (let [x (getf)] 42))'})
case('checked-integer-control',semantic,inputs=('target.coil',),files={'target.coil':'(module target) (defn main [] (-> i64) 42)'})
case('raw-semantic-control',semantic,stdin='(let [x 1.25] x)')
case('run-in-last-value','(defn main [(x Code) (y Code)] (-> Code) `(counts ~(p/code-count x) ~(p/code-count y)))',inputs=('one.coil','two.coil'),files={'first/one.coil':'wrong','first/two.coil':'wrong','second/one.coil':'x y','second/two.coil':'z'},flags=('--run-in','first','--run-in','second'))
case('identity-dev-stdin','(defn main [(input Code)] (-> Code) input)',inputs=('/dev/stdin',),stdin='(inc 41)')
case('identity-run-in-stdin','(defn main [(input Code)] (-> Code) input)',inputs=('stdin',),flags=('--run-in','/dev'),stdin='(inc 41)')
typed_lookup = """(defn seek [(node Code) (needle Code)] (-> Code)
 (if (and (p/code-eq node needle) (= (p/code-file node) "target.coil")) node
   (if (p/code-list? node) (seek-children node needle 0) `missing)))
(defn seek-children [(node Code) (needle Code) (at i64)] (-> Code)
 (if (< at (p/code-count node))
   (let [found (seek (p/code-nth node at) needle)]
     (if (p/code-eq found `missing) (seek-children node needle (+ at 1)) found)) `missing))
(defn main [(input Code)] (-> Code)
 (let [node (seek input NEEDLE)]
   (if (p/code-eq node `missing) `not-found
     (match (p/type-of node) (p/TypeIs [type] type) (p/TypeUnknown [] `unknown)))))"""
query_cases=[
 ('checked-discard-type','(defn probe [] (-> i64) 17 23)','`17','i64\n'),
 ('checked-generic-template','(defn identity [T] [(x T)] (-> T) (do x)) (defn probe [] (-> i64) (identity [i64] 17))','`(do x)','T\n'),
 ('checked-ascription','(defn probe [] (-> i64) (: 17 u8) 23)','`(: 17 u8)','u8\n'),
 ('checked-fresh-constructor','(defstruct Point [(value i64)]) (defn probe [] (-> i64) (Point :value 17) 23)','`(Point :value 17)','(mut target.Point)\n'),
 ('checked-constant-call','(defn supply [] (-> f64) 1.25) (const value (supply)) (defn probe [] (-> i64) 23)','`(supply)','f64\n'),
 ('checked-annotation-call','(defannotation :flag bool) (defn mark [] (-> bool) true) (defn probe :flag (mark) [] (-> i64) 23)','`(mark)','bool\n'),
 ('checked-second-annotation','(defannotation :flag bool) (defannotation :weight f64) (defn mark [] (-> bool) true) (defn weight [] (-> f64) 1.25) (defn probe :flag (mark) :weight (weight) [] (-> i64) 23)','`(weight)','f64\n'),
 ('checked-return-literal','(defn probe [] (-> u8) 17)','`17','i64\n'),
 ('checked-ascribed-literal','(defn probe [] (-> i64) (: 17 u8) 23)','`17','i64\n'),
 ('checked-argument-literal','(defn take [(x u8)] (-> u8) x) (defn probe [] (-> i64) (take 17) 23)','`17','i64\n'),
 ('checked-return-float','(defn probe [] (-> f32) 1.25)','`1.25','f64\n'),
 ('checked-ascribed-float','(defn probe [] (-> i64) (: 1.25 f32) 23)','`1.25','f64\n'),
 ('checked-contextual-conditional','(defn probe [] (-> u8) (if true 17 19))','`(if true 17 19)','u8\n'),
 ('checked-wide-integer','(defn probe [] (-> u64) 18446744073709551615)','`18446744073709551615','u64\n')]
for name,source,needle,expected in query_cases:
 case(name,typed_lookup.replace('NEEDLE',needle),inputs=('target.coil',),files={'target.coil':'(module target) '+source})
# User-declared answer schemas can reverse the native discriminants.
custom_answer='(defsum Answer (TypeUnknown) (TypeIs [(type Code)])) (defprimitive query [(node Code)] (-> Answer) :type-of) '
case('checked-answer-schema',custom_answer+typed_lookup.replace('p/type-of','query').replace('p/TypeIs','TypeIs').replace('p/TypeUnknown','TypeUnknown').replace('NEEDLE','`(getf)'),inputs=('target.coil',),files={'target.coil':'(module target) (defn getf [] (-> f64) 1.25) (defn probe [] (-> i64) (getf) 17)'})
case('raw-answer-schema',custom_answer+'(defn main [(input Code)] (-> Code) (match (query (p/code-nth input 0)) (TypeIs [type] type) (TypeUnknown [] `unknown)))',stdin='(getf)')
report_cases={}
case('diagnostic-warn-result','(defn main [(input Code)] (-> Code) `(value ~(p/warn (p/code-nth input 0) "warning")))',stdin='hello')
report_cases['diagnostic-warn-result']={'exit': 0, 'stdout': '(value 0)\n'}
case('diagnostic-report-result','(extern puts [(ptr i8)] (-> i32)) (defn main [(input Code)] (-> Code) (let [r (p/report (p/code-nth input 0) "error")] (puts c"after report") `(value ~r)))',stdin='hello')
report_cases['diagnostic-report-result']={'exit': 1, 'stdout': 'after report\n'}
case('diagnostic-warn-error','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 0) "before") (p/error "stopped"))',stdin='hello')
report_cases['diagnostic-warn-error']={'exit': 1, 'stdout': ''}
case('diagnostic-report-error','(defn main [(input Code)] (-> Code) (p/report (p/code-nth input 0) "before") (p/error "stopped"))',stdin='hello')
report_cases['diagnostic-report-error']={'exit': 1, 'stdout': ''}
case('diagnostic-unlocated','(defn main [] (-> Code) (p/warn `hello "unlocated") `done)',stdin='')
report_cases['diagnostic-unlocated']={'exit': 0, 'stdout': 'done\n'}
case('diagnostic-node-string','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 0) `"message") `done)',stdin='hello')
report_cases['diagnostic-node-string']={'exit': 1, 'stdout': ''}
case('diagnostic-multiline','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 0) "many lines") `done)',stdin='\n(foo\n bar)\n')
report_cases['diagnostic-multiline']={'exit': 0, 'stdout': 'done\n'}
case('diagnostic-long-line','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 1) "wide line") `done)',stdin='xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx hello zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz')
report_cases['diagnostic-long-line']={'exit': 0, 'stdout': 'done\n'}
case('diagnostic-warn-report','(defn main [(input Code)] (-> Code) (p/warn (p/code-nth input 0) "warning one") (p/report (p/code-nth input 1) "error two") (p/warn (p/code-nth input 0) "warning three") `done)',stdin='hello world')
report_cases['diagnostic-warn-report']={'exit': 1, 'stdout': ''}
case('diagnostic-no-origin','(defn main [] (-> Code) (p/warn (p/code-list-done (p/code-list-new)) \"no origin\") `done)')
report_cases['diagnostic-no-origin']=dict(exit=0,stdout='done\n')
case('diagnostic-native-warn','(defn* marker [] (-> Code) (p/warn `site "macro warning") `(do)) (marker) (defn main [] (-> i64) 7)')
report_cases['diagnostic-native-warn']={'exit': 7, 'stdout': ''}
case('diagnostic-native-report','(defn* marker [] (-> Code) (p/report `site "macro reported") `(do)) (marker) (defn main [] (-> i64) 7)')
report_cases['diagnostic-native-report']={'exit': 1, 'stdout': ''}
case('diagnostic-native-two-reports','(defn* first [] (-> Code) (p/report `first-site "first macro") `(do)) (defn* second [] (-> Code) (p/report `second-site "second macro") `(do)) (first) (second) (defn main [] (-> i64) 7)')
report_cases['diagnostic-native-two-reports']={'exit': 1, 'stdout': ''}
negative={'stdin-parse-error','two-missing-input','two-extra-input','generator-extra-input','fragment-missing-file','loaded-program-error','mixed-parameter','non-code-result','variadic-main','report-stdin','multiple-reports','raised-error'}
expected_text={'scalar-code':'42\n','empty-program':'','identity-stdin':'((inc 41) 7)\n','identity-dash':'((inc 41))\n','identity-dev-stdin':'((inc 41))\n','identity-run-in-stdin':'((inc 41))\n','stdin-empty':'()\n','two-fragments':'(counts 2 1)\n','two-fragments-dash':'(counts 1 3)\n','helper-tower':'(wrapped (hello))\n','nine-parameters':'(42)\n','raw-query-unknown':'unknown\n','warn-stdin':'done\n','run-in-fragments':'(counts 2 1)\n','explicit-input-boundary':'(counts 2 1)\n','run-in-last-value':'(counts 2 1)\n','checked-inferred-type':'found-float\n','checked-integer-control':'no-float\n','raw-semantic-control':'no-float\n'}
expected_text.update({name:expected for name,source,needle,expected in query_cases})
expected_text.update(registered_cases)
expected_text.update({name:expected['stdout'] for name,expected in pipeline_cases.items()})
expected_text.update({name:expected['stdout'] for name,expected in report_cases.items()})
expected_text.update({'checked-answer-schema':'f64\n','raw-answer-schema':'unknown\n'})
rows=[]
with tempfile.TemporaryDirectory(prefix='code-main-',dir=args.output.parent.resolve()) as temporary:
 root=Path(temporary)
 for spec in cases:
  if args.name and spec['name']!=args.name:continue
  folder=root/spec['name'];folder.mkdir();(folder/'main.coil').write_text(spec['source'])
  for name,text in spec['files'].items():
   file=folder/name;file.parent.mkdir(parents=True,exist_ok=True);file.write_text(text)
  row=dict(case=spec['name'],source=spec['source'],inputs=spec['inputs'],stdin=spec['stdin'],files=spec['files'])
  command=['run','main.coil',*spec['flags'],*spec['inputs']]
  for label,binary in [('reference',args.reference),('candidate',args.candidate)]:
   run=subprocess.run([str(binary.resolve()),*command],cwd=folder,env=env,input=spec['stdin'],text=True,capture_output=True,timeout=120)
   row[label]=dict(exit=run.returncode,stdout=run.stdout.replace(str(folder),'<case>'),stderr=run.stderr.replace(str(folder),'<case>'))
   if spec['name'] in {'generator','plain-fresh-roundtrip','registered-fresh-source','registered-collision-source'}:
    roundtrip=None
    if run.returncode==0:
     generated=folder/'generated.coil';generated.write_text(run.stdout)
     try:
      executed=subprocess.run([str(binary.resolve()),'run','generated.coil'],cwd=folder,env=env,text=True,capture_output=True,timeout=120)
      roundtrip=dict(exit=executed.returncode,stdout=executed.stdout,stderr=executed.stderr.replace(str(folder),'<case>'))
     finally:generated.unlink()
    row[label]['roundtrip']=roundtrip

  expected_exit=pipeline_cases[spec['name']]['exit'] if spec['name'] in pipeline_cases else report_cases[spec['name']]['exit'] if spec['name'] in report_cases else (42 if spec['name'] in {'normal-main','ordinary-main-with-registration'} else (1 if spec['name'] in negative else 0))
  assert row['reference']['exit']==expected_exit,(spec['name'],row['reference'])
  if spec['name']=='generator':assert row['reference']['roundtrip']==dict(exit=42,stdout='',stderr=''),row
  if spec['name'] in {'registered-fresh-source','registered-collision-source'}:
   expected_roundtrip=dict(exit=(1 if spec['name']=='registered-fresh-source' else 3),stdout='',stderr='')
   assert row['reference']['roundtrip']==row['candidate'].get('roundtrip')==expected_roundtrip,row
  if spec['name'] in expected_text:assert row['reference']['stdout']==expected_text[spec['name']],row
  row['exact']=row['reference']==row['candidate'];row['outcome']=all(row['reference'][k]==row['candidate'][k] for k in ['exit','stdout'])
  if spec['name'] in pipeline_cases or spec['name'] in registered_cases or spec['name'] in {'registered-transform-entry','registered-transform-stdin','registered-transform-raw','registered-transform-two-files','registered-transform-chain','registered-transform-duplicates','registered-transform-once','registered-checker-entry','ordinary-main-with-registration'} or spec['name'] in report_cases or spec['name'] in {'warn-stdin','report-stdin','multiple-reports','stdin-parse-error'}:
   assert row['exact'],row
  # Closed type-query contracts remain strict even when unrelated differences
  # are being observed. The integer-only negative control excludes stdlib facts.
  if spec['name'] in {name for name,source,needle,expected in query_cases} | {'checked-inferred-type','checked-integer-control','raw-query-unknown','raw-semantic-control','checked-answer-schema','raw-answer-schema'}:
   assert row['candidate']['exit']==0 and row['candidate']['stdout']==expected_text[spec['name']],row
  # The original's late implicit-stdin source view is a reported bug. Require
  # real source coordinates in the rewrite; retain raw exact/outcome scores.
  row['documented_fix']=(spec['name']=='stdin-location' and row['reference']==dict(exit=0,stdout='(at "" 0 0)\n',stderr='') and row['candidate']==dict(exit=0,stdout='(at "/dev/stdin" 2 3)\n',stderr=''))
  if spec['name']=='plain-fresh-roundtrip':
   row['documented_fix']=(row['reference']==dict(exit=0,stdout='(module generated)\n(defn main [] (-> i64) (let [tmp 1 tmp 2] (+ tmp tmp)))\n',stderr='',roundtrip=dict(exit=4,stdout='',stderr='')) and row['candidate']==dict(exit=0,stdout='(module generated)\n(defn main [] (-> i64) (let [tmp__1 1 tmp__2 2] (+ tmp__1 tmp__2)))\n',stderr='',roundtrip=dict(exit=3,stdout='',stderr='')))
   assert row['documented_fix'],row
  rows.append(row);args.output.write_text(json.dumps(rows,indent=2)+'\n');print(spec['name'],row['reference']['exit'],row['candidate']['exit'],row['outcome'],flush=True)
if not args.observe:assert all(row['exact'] or row['documented_fix'] for row in rows),[row['case'] for row in rows if not (row['exact'] or row['documented_fix'])]
