"""`coil interp` and the interpreted metaprogram engine (COIL_META_INTERP=1), compared with the pinned compiler."""
from pathlib import Path
import argparse, json, os, subprocess, tempfile
parser=argparse.ArgumentParser()
for key in ['reference','candidate','output']:parser.add_argument('--'+key,type=Path,required=True)
args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+env['PATH'])
cases=[]
# mode 'interp' runs `coil interp main.coil ARGV`; mode 'meta' builds with
# COIL_META_INTERP set to `meta` and runs the executable, or reports the build.
def case(name,source,argv=(),mode='interp',meta='1',files=None):
 cases.append(dict(name=name,source=source,argv=list(argv),mode=mode,meta=meta,files=files or {}))
case('exit-status','(defn main [] (-> i64) 42)')
case('print-and-status','(defn main [] (-> i64) (println "hello {}" (+ 40 2)) 3)')
case('arguments','(import "coil.args" :use [init! nth]) (defn main [(argc i32) (argv (ptr (ptr i8)))] (-> i64) (init! argc argv) (for i (range 0 (coil.args/count)) (println "{}" (nth i))) (coil.args/count))',argv=('alpha','beta'))
case('wrapping-arithmetic','(import "coil.primitive" :as primitive) (defn main [] (-> i64) (let [x (: 250 u8)] (println "{} {} {}" (primitive/iadd x (: 10 u8)) (/ -7 2) (% -7 2)) 0))')
case('loops-and-tail-calls','(defn count [(n i64) (acc i64)] (-> i64) (if (= n 0) acc (count (- n 1) (+ acc 1)))) (defn main [] (-> i64) (let [(mut s) 0] (for i (range 0 1000) (set! s (+ s i))) (println "{} {}" s (count 5000000 0)) 0))')
case('structs-sums-match','(defstruct P [(x i64) (y i64)]) (defsum S (A [(n i64)]) (B [(p P)]) (C)) (defn f [(s S)] (-> i64) (match s (A [n] n) (B [p] (+ (.x p) (.y p))) (C [] -1))) (defn main [] (-> i64) (println "{} {} {}" (f (A 1)) (f (B (P :x 2 :y 3))) (f (C))) 0)')
case('heap-and-drops','(import "coil.arraylist" :use [ArrayList]) (import "coil.alloc" :use [malloc-allocator]) (defn main [] (-> i64) (let [(mut xs) (ArrayList::new [i64] (malloc-allocator))] (for i (range 0 100) (push! (mut xs) (* i i))) (println "{} {}" (len xs) (get xs 99)) (free! (mut xs)) 0))')
case('c-calls-and-callbacks','(import "coil.primitive" :as primitive) (import "coil.cc" :as cc) (extern qsort :cc (cc/C) [(ptr i8) u64 u64 (fnptr (cc/C) [(ptr i8) (ptr i8)] i32)] (-> void)) (defn cmp [(a (ptr i8)) (b (ptr i8))] (-> i32) :cc (cc/C) (let [x (load (primitive/cast (ptr i64) a)) y (load (primitive/cast (ptr i64) b))] (if (< x y) (: -1 i32) (if (> x y) (: 1 i32) (: 0 i32))))) (defn main [] (-> i64) (let [(mut xs) [(: 5 i64) 3 9 1]] (qsort (primitive/cast (ptr i8) (mut xs)) 4 8 (fnptr-of cmp)) (println "{} {} {} {}" (get xs 0) (get xs 1) (get xs 2) (get xs 3)) 0))')
case('panic','(defn main [] (-> i64) (panic "stopped at {}" 7))')
case('machine-code-refused','(import "coil.primitive" :as primitive) (defn f [] (-> i64) (primitive/machine-code (Aarch64) 0x40 0x05 0x80 0xd2 0xc0 0x03 0x5f 0xd6)) (defn main [] (-> i64) (f))')
case('wide-integers-refused','(defn main [] (-> i64) (let [x (: 1 i128)] (cast i64 (+ x x))))')
case('missing-file','',argv=('--missing',))
case('meta-macro','(defn twice [(x Code)] (-> Code) `(+ ~x ~x)) (defn main [] (-> i64) (println "{}" (twice 21)) 0)',mode='meta')
case('meta-comptime','(defn fact [(n i64)] (-> i64) (if (= n 0) 1 (* n (fact (- n 1))))) (defn main [] (-> i64) (println "{} {}" (comptime (fact 10)) (comptime "text")) 0)',mode='meta')
case('meta-program-queries','(import "coil.primitive" :as primitive) (import "coil.meta" :as meta) (defn leaf [] (-> i64) 1) (defn top [] (-> i64) (+ (leaf) 1)) (defn check [(modules Code)] (-> Code) (match (meta/definition-kind `main.leaf) (primitive/KindIs [k] (match k (primitive/Function [] 0) (_ (primitive/error "leaf is not KindIs Function")))) (_ (primitive/error "leaf has no kind"))) (for d (iter (meta/answered (meta/dependencies `main.top))) (primitive/warn d (primitive/code-str d ""))) `0) (checker check) (defn main [] (-> i64) (println "{}" (top)) 0)',mode='meta')
case('meta-expansion-allocator','(import "gen" :use [count-up]) (defn main [] (-> i64) (println "{}" (count-up 5)) 0)',mode='meta',files={'gen.coil':'(module gen) (import "coil.primitive" :as primitive) (import "coil.meta" :use [expansion-allocator]) (import "coil.arraylist" :use [ArrayList]) (defn count-up [(n Code)] (-> Code) (let [(mut xs) (ArrayList::new [i64] (expansion-allocator))] (for i (range 0 (primitive/code-int n)) (push! (mut xs) (* i i))) (let [(mut total) 0] (for x xs (set! total (+ total x))) (free! (mut xs)) `~total)))'})
case('meta-wide-refused','(defn main [] (-> i64) (comptime (cast i64 (* (: 3 i128) (: 4 i128)))))',mode='meta')
case('meta-selection-invalid','(defn main [] (-> i64) 0)',mode='meta',meta='2')
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-interp-cli-',dir=args.output.parent.resolve()) as folder:
 for c in cases:
  folder=Path(folder);pair=[]
  for name,binary in [('reference',args.reference.resolve()),('rewrite',args.candidate.resolve())]:
   d=folder/(c['name']+'-'+name);d.mkdir()
   for f,s in c['files'].items():(d/f).write_text(s)
   e=dict(env)
   if c['mode']=='interp':
    argv=c['argv']
    if argv==['--missing']:cmd=[str(binary),'interp','absent.coil']
    else:(d/'main.coil').write_text(c['source']);cmd=[str(binary),'interp','main.coil',*argv]
    p=subprocess.run(cmd,cwd=d,env=e,capture_output=True,timeout=300,stdin=subprocess.DEVNULL)
    pair.append(dict(compiler=name,step='interp',exit=p.returncode,stdout=p.stdout.decode(errors='replace'),stderr=p.stderr.decode(errors='replace')))
   else:
    (d/'main.coil').write_text(c['source']);e['COIL_META_INTERP']=c['meta']
    b=subprocess.run([str(binary),'build','main.coil','-o','main'],cwd=d,env=e,capture_output=True,timeout=600)
    if b.returncode:pair.append(dict(compiler=name,step='build',exit=b.returncode,stdout=b.stdout.decode(errors='replace'),stderr=b.stderr.decode(errors='replace')));continue
    p=subprocess.run([str(d/'main')],cwd=d,env=env,capture_output=True,timeout=60,stdin=subprocess.DEVNULL)
    pair.append(dict(compiler=name,step='run',exit=p.returncode,stdout=p.stdout.decode(errors='replace'),stderr=p.stderr.decode(errors='replace')))
  r,w=pair
  match=r['step']==w['step'] and r['exit']==w['exit'] and r['stdout']==w['stdout']
  exact=match and r['stderr']==w['stderr']
  rows.append(dict(case=c,observations=pair,outcome_match=match,exact_match=exact));args.output.write_text(json.dumps(rows,indent=2))
  print(c['name'],match,exact,[(o['step'],o['exit'],o['stderr'][-160:]) for o in pair],flush=True)
print(len(rows),'cases;',sum(r['outcome_match'] for r in rows),'outcome;',sum(r['exact_match'] for r in rows),'exact')
assert all(r['outcome_match'] for r in rows),[r['case']['name'] for r in rows if not r['outcome_match']]
