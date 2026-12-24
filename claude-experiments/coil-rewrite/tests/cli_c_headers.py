"""Checked C headers, declarator validity, native linkage and public CLI phase effects."""
from pathlib import Path
import argparse,json,os,subprocess
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--observe',action='store_true');p.add_argument('--name',default='');a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
cases=[{'name': 'empty',
  'source': '(module lib)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'return 42;'},
 {'name': 'scalar',
  'source': '(module lib) (export-c answer) (defn answer [(x i8) (flag bool) (y f64)] (-> u64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'return answer(-1,true,0.0)==42 ? 42 : 1;'},
 {'name': 'alias',
  'source': '(module lib) (export-c [answer :as "public_answer"]) (defn answer [] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'return (int)public_answer();'},
 {'name': 'pair',
  'source': '(module lib) (defstruct Pair [(x i64) (y f64)]) (export-c answer) (defn answer [(v '
            'Pair)] (-> Pair) v)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Pair v=answer((Pair){42,0.0});return (int)v.x;'},
 {'name': 'nested',
  'source': '(module lib) (defstruct Inner [(x i32)]) (defstruct Outer [(child Inner) (n u64)]) '
            '(export-c answer) (defn answer [(v Outer)] (-> Outer) v)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Outer v=answer((Outer){{42},0});return (int)v.child.x;'},
 {'name': 'pointer',
  'source': '(module lib) (defstruct Pair [(x i64) (y i64)]) (export-c answer) (defn answer [(v '
            '(ptr Pair))] (-> (ptr Pair)) v)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Pair v={20,22};return answer(&v)==&v ? 42 : 1;'},
 {'name': 'array',
  'source': '(module lib) (export-c answer) (defn answer [(v (array i64 2))] (-> (array i64 2)) v)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'callback',
  'source': '(module lib) (import "coil.cc" :as cc) (export-c answer) (defn answer [(f (fnptr '
            '(cc/C) [i64] i64))] (-> (fnptr (cc/C) [i64] i64)) f)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'return (int)answer(plus)(40);',
  'original-bug': 'cheader-function-pointer-return-declarator'},
 {'name': 'fast',
  'source': '(module lib) (import "coil.cc" :as cc) (export-c answer) (defn answer :cc (cc/Fast) '
            '[] (-> i64) 42)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'sum',
  'source': '(module lib) (defsum Value (A) (B [(n i64)])) (export-c answer) (defn answer [] (-> '
            'Value) (A))',
  'argv': ['cheader', 'main.coil']},
 {'name': 'generic-result',
  'source': '(module app) (defstruct Box [T] [(value T)]) (export-c answer) (defn answer [] (-> '
            '(Box i64)) (Box :value 42))',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Box__i64 v=answer();return (int)v.value;'},
 {'name': 'pointer-field',
  'source': '(module app) (defstruct Node [(next (ptr Node)) (n i64)]) (export-c answer) (defn '
            'answer [(p (ptr Node))] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Node n={0,42};return (int)answer(&n);'},
 {'name': 'array-field',
  'source': '(module app) (defstruct Box [(data (array i64 3))]) (export-c answer) (defn answer '
            '[(p Box)] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Box b={{1,2,3}};return (int)answer(b);'},
 {'name': 'callback-field',
  'source': '(module app) (import "coil.cc" :as cc) (defstruct Box [(f (fnptr (cc/C) [i64] i64))]) '
            '(export-c answer) (defn answer [(p Box)] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Box b={plus};return (int)answer(b);',
  'original-bug': 'cheader-function-pointer-return-declarator'},
 {'name': 'packed',
  'source': '(module app) (defstruct Box :layout (Packed) [(x i8) (y i64)]) (export-c answer) '
            '(defn answer [(p Box)] (-> i64) 42)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'void-pointer',
  'source': '(module app) (export-c answer) (defn answer [(x (ptr void))] (-> (ptr void)) x)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'reference',
  'source': '(module app) (defstruct Box [(n i64)]) (export-c answer) (defn answer [(x (ref Box))] '
            '(-> i64) (.n x))',
  'argv': ['cheader', 'main.coil']},
 {'name': 'packed-valid',
  'source': '(module app) (import "coil.layout" :as layout) (defstruct Box :layout (layout/Packed) '
            '[(x i8) (y i64)]) (export-c answer) (defn answer [(p (ptr Box))] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Box b={1,41};return (int)answer(&b);',
  'assertion': '__alignof__(Box)==1 && sizeof(Box)==9'},
 {'name': 'aligned-valid',
  'source': '(module app) (import "coil.layout" :as layout) (defstruct Box :layout (layout/Align '
            '16) [(x i8) (y i64)]) (export-c answer) (defn answer [(p (ptr Box))] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Box b={1,41};return (int)answer(&b);',
  'assertion': '__alignof__(Box)==16',
  'original-bug': 'cheader-drops-explicit-struct-alignment'},
 {'name': 'cli/help',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', '--help']},
 {'name': 'cli/no-file',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader']},
 {'name': 'cli/output',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '-o', 'out.h']},
 {'name': 'cli/quiet-output',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '-o', 'out.h', '--quiet']},
 {'name': 'cli/missing-parent',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '-o', 'absent/out.h'],
  'original-bug': 'cheader-ignores-output-write-failure'},
 {'name': 'cli/missing-output-value',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '-o']},
 {'name': 'cli/unknown-flag',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '--not-an-option']},
 {'name': 'cli/invalid-source-preserves-output',
  'source': '(module app) (defn broken [] (-> i64) missing)',
  'argv': ['cheader', 'main.coil', '-o', 'out.h'],
  'initial_header': 'KEEP\n'},
 {'name': 'cli/generated-export',
  'source': '(module app) (import "coil.primitive" :as p) (defn emit [] (-> Code) `(defn* '
            "~(p/syntax->datum 'answer) [] (-> i64) 42)) (emit) (export-c answer)",
  'argv': ['cheader', 'main.coil', '-o', 'out.h']},
 {'name': 'cli/effect-cheader',
  'source': '(module app) (extern puts [(ptr i8)] (-> i32)) (defn pass [(program Code)] (-> Code) '
            '(puts c"phase") program) (transform pass) (export-c answer) (defn answer [] (-> i64) '
            '42) (defn main [] (-> i64) 42)',
  'argv': ['cheader', 'main.coil', '-o', 'out.h']},
 {'name': 'cli/effect-build-header',
  'source': '(module app) (extern puts [(ptr i8)] (-> i32)) (defn pass [(program Code)] (-> Code) '
            '(puts c"phase") program) (transform pass) (export-c answer) (defn answer [] (-> i64) '
            '42) (defn main [] (-> i64) 42)',
  'argv': ['build', 'main.coil', '-O2', '--quiet', '-o', 'program', '--emit-header', 'out.h']},
 {'name': 'cli/standalone-use-is-ignored',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'files': {'maker.coil': '(module maker) (extern puts [(ptr i8)] (-> i32)) (defn pass [(program '
                          'Code)] (-> Code) (puts c"used") program) (transform pass)'},
  'argv': ['cheader', 'main.coil', '--use', 'maker', '-o', 'out.h']},
 {'name': 'cli/build-use-runs-again-for-header',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'files': {'maker.coil': '(module maker) (extern puts [(ptr i8)] (-> i32)) (defn pass [(program '
                          'Code)] (-> Code) (puts c"used") program) (transform pass)'},
  'argv': ['build',
           'main.coil',
           '-O2',
           '--quiet',
           '--use',
           'maker',
           '-o',
           'program',
           '--emit-header',
           'out.h']},
 {'name': 'cli/space-output',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'directories': ['a folder'],
  'argv': ['cheader', 'main.coil', '-o', 'a folder/a header.h']},
 {'name': 'cli/null-output',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['cheader', 'main.coil', '-o', '/dev/null']},
 {'name': 'cli/build-header-order',
  'source': '(module app) (export-c answer) (defn answer [] (-> i64) 42) (defn main [] (-> i64) '
            '42)',
  'argv': ['build', 'main.coil', '-O2', '-o', 'program', '--emit-header', 'out.h']},
 {'name': 'invalid-integer-width',
  'source': '(module app) (export-c answer) (defn answer [] (-> i128) 42)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'callback-array-result',
  'source': '(module app) (import "coil.cc" :as cc) (export-c answer) (defn answer [(f (fnptr '
            '(cc/C) [] (array i64 2)))] (-> (fnptr (cc/C) [] (array i64 2))) f)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'callback-array-argument',
  'source': '(module app) (import "coil.cc" :as cc) (export-c answer) (defn answer [(f (fnptr '
            '(cc/C) [(array i64 2)] i64))] (-> (fnptr (cc/C) [(array i64 2)] i64)) f)',
  'argv': ['cheader', 'main.coil']},
 {'name': 'opaque-sum',
  'source': '(module app) (defsum Hidden (Empty) (Value [(n i64)])) (export-c answer) (defn answer '
            '[(p (ptr Hidden))] (-> (ptr Hidden)) p)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'return answer((Hidden*)0)==(Hidden*)0 ? 42 : 1;',
  'original-bug': 'cheader-opaque-sum-pointer-crash'},
 {'name': 'pointer-field-dependency',
  'source': '(module app) (defstruct Child [(x i64)]) (defstruct Parent [(p (ptr Child))]) '
            '(export-c answer) (defn answer [(v Parent)] (-> i64) 42)',
  'argv': ['cheader', 'main.coil'],
  'caller': 'Child child={42};Parent value={&child};return (int)answer(value);',
  'original-bug': 'cheader-omits-pointer-field-dependency'},
 {'name': 'projection/replacement',
  'source': '(module app) (import "coil.primitive" :as p) (defn pass [(program Code)] (-> Code) '
            "`(do (app (export-c ~(p/syntax->datum 'answer)) (defn* ~(p/syntax->datum 'answer) [] "
            '(-> i64) 42)))) (transform pass)',
  'argv': ['cheader', 'main.coil', '-o', 'out.h'],
  'caller': 'return (int)answer();'},
 {'name': 'projection/extension',
  'source': '(module app) (import "coil.primitive" :as p) (defn pass [(program Code)] (-> Code) '
            '(let [(mut present) false] (for i (range 0 (p/code-count program)) (let [m (get '
            'program i)] (when (= (p/code-str (get m 0)) "extra") (set! present true)))) (if '
            "present program `(do ~@program (extra (export-c ~(p/syntax->datum 'answer)) (defn* "
            "~(p/syntax->datum 'answer) [] (-> i64) 42)))))) (transform pass)",
  'argv': ['cheader', 'main.coil', '-o', 'out.h'],
  'caller': 'return (int)answer();'}]

root=a.output.parent/(a.output.stem+'-cases');root.mkdir(exist_ok=False);rows=[]
def invoke(args,folder):
 q=subprocess.run(args,cwd=folder,env=E,capture_output=True,text=True)
 return dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
for c in cases:
 if a.name and not c['name'].startswith(a.name):continue
 row=dict(case=c['name'],source=c['source'],argv=c['argv'],original_bug=c.get('original-bug'))
 for label,path in [('reference',a.reference),('candidate',a.candidate)]:
  folder=(root/c['name']/label).resolve();folder.mkdir(parents=True);(folder/'main.coil').write_text(c['source'])
  for name,text in c.get('files',{}).items():(folder/name).write_text(text)
  for name in c.get('directories',[]):(folder/name).mkdir(parents=True)
  if 'initial_header' in c:(folder/'out.h').write_text(c['initial_header'])
  binary=str(path.resolve());z=invoke([binary,*c['argv']],folder)
  option='--emit-header' if c['argv'][0]=='build' else '-o'
  output=c['argv'][c['argv'].index(option)+1] if option in c['argv'] and c['argv'].index(option)+1<len(c['argv']) else None
  header=(folder/output).read_text() if output and (folder/output).is_file() else z['stdout'] if z['exit']==0 and c['argv'][0]=='cheader' and not output and c['name']!='cli/help' else None
  z['header']=header
  if header is not None and z['exit']==0:
   (folder/'generated.h').write_text(header)
   assertion=c.get('assertion')
   checks=('\n#ifdef __cplusplus\nstatic_assert('+assertion+',"header layout");\n#else\n_Static_assert('+assertion+',"header layout");\n#endif\n') if assertion else ''
   caller='#include "generated.h"\n'+checks+'static int64_t plus(int64_t x){return x+2;}\nint main(void){'+c.get('caller','return 42;')+'}\n';(folder/'caller.c').write_text(caller)
   z['c_syntax']=invoke(['cc','-std=c11','-fsyntax-only','caller.c'],folder)
   z['cpp_syntax']=invoke(['c++','-x','c++','-std=c++17','-fsyntax-only','caller.c'],folder)
   if 'caller' in c and z['c_syntax']['exit']==z['cpp_syntax']['exit']==0:
    z['object']=invoke([binary,'emit-obj','main.coil','-O2','-o','out.o'],folder)
    if z['object']['exit']==0:
     z['link']=invoke(['cc','caller.c','out.o','-o','caller'],folder)
     if z['link']['exit']==0:z['run']=invoke([str(folder/'caller')],folder)
     z['cpp_link']=invoke(['c++','-std=c++17','-x','c++','caller.c','-x','none','out.o','-o','cpp-caller'],folder)
     if z['cpp_link']['exit']==0:z['cpp_run']=invoke([str(folder/'cpp-caller')],folder)
  z['program_exists']=(folder/'program').is_file()
  if z['program_exists'] and z['exit']==0:z['program_run']=invoke([str(folder/'program')],folder)
  row[label]=z
 ref,got=row['reference'],row['candidate']
 same=ref['exit']==got['exit'] and ref['stdout']==got['stdout'] and ref['header']==got['header']
 if ref['exit']==0 and ref.get('header') and not c.get('original-bug'):
  same=same and ref.get('c_syntax',{}).get('exit')==ref.get('cpp_syntax',{}).get('exit')==0
 if got['exit']==0 and got.get('header'):
  same=same and got.get('c_syntax',{}).get('exit')==got.get('cpp_syntax',{}).get('exit')==0
 if 'caller' in c:same=same and got.get('run',{}).get('exit')==got.get('cpp_run',{}).get('exit')==42
 if got['exit']==0 and c['argv'][0]=='build':same=same and got.get('program_run',{}).get('exit')==42 and got['header'] is not None
 if c.get('original-bug') in ['cheader-function-pointer-return-declarator','cheader-drops-explicit-struct-alignment','cheader-omits-pointer-field-dependency']:
  same=ref['exit']==got['exit']==0 and got.get('c_syntax',{}).get('exit')==got.get('cpp_syntax',{}).get('exit')==0 and got.get('run',{}).get('exit')==got.get('cpp_run',{}).get('exit')==42
 if c.get('original-bug')=='cheader-opaque-sum-pointer-crash':same=got['exit']==0 and got.get('c_syntax',{}).get('exit')==got.get('cpp_syntax',{}).get('exit')==0 and got.get('run',{}).get('exit')==got.get('cpp_run',{}).get('exit')==42
 if c.get('original-bug')=='cheader-ignores-output-write-failure':same=got['exit']==1 and got['stdout']=='' and got['header'] is None and 'cannot write' in got['stderr']
 if c['name']=='invalid-integer-width':same=same and ref['stderr']==got['stderr']
 row['matches']=same;rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n');print(c['name'],same,flush=True)
 if not a.observe:assert same,row
print(len(rows),'header cases;',sum(x['matches'] for x in rows),'passing;',sum(not x['matches'] for x in rows),'remaining')
