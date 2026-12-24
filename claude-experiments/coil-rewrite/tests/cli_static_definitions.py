from pathlib import Path
import os,json,subprocess,tempfile,argparse
# Static definitions: a def's value is static storage laid out at compile time,
# read in place, and a value the compiler cannot read back is rejected by type
# with the reference's wording. Exit status and stdout must match; when the
# reference reports an error, its first line must match exactly.
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
cases=[]
def add(name,text):cases.append(dict(name=name,text=text))
add('int-array','(def SET [1 2 1 3])\n(defn main [] (-> i64) (get SET 3))\n')
add('sum-array','(defsum B (Min) (Max))\n(def ALL [(Min) (Max)])\n(defn main [] (-> i64) (match (get ALL 1) (Max [] 7) (Min [] 1)))\n')
add('generic-sum','(import "coil.result" :use *)\n(def O (Some 4))\n(defn main [] (-> i64) (match O (Some [x] x) (None [] 0)))\n')
add('computed-generic-sum','(import "coil.result" :use *)\n(defn mk [] (-> (Option i64)) (Some 4))\n(def O (mk))\n(defn main [] (-> i64) (match O (Some [x] x) (None [] 0)))\n')
add('computed-elements','(defstruct P [(a i64)])\n(defn mk [(n i64)] (-> P) (P :a n))\n(def X [(mk 1) (mk 2)])\n(defn main [] (-> i64) (.a (get X 1)))\n')
add('slice-view','(def X (: [10 20 30] (slice i64)))\n(defn sum [(s (slice i64))] (-> i64) (+ (get s 0) (get s 2)))\n(defn main [] (-> i64) (sum X))\n')
add('heap-slice','(import "coil.primitive" :as primitive)\n(defn mk [] (-> (slice i64)) (let [p (primitive/alloc-heap (array i64 3))] (primitive/store! p [4 5 6]) (slice::new [i64] (primitive/cast (ptr i64) p) 3)))\n(def H (mk))\n(defn main [] (-> i64) (get H 2))\n')
add('out-of-order-fields','(defstruct N [(n i64) (m i64)])\n(def X (N :m 3 :n 2))\n(defn main [] (-> i64) (.m X))\n')
add('c-string-field','(defstruct N [(name (ptr i8)) (n i64)])\n(def X (N :name c"ab" :n 2))\n(defn main [] (-> i64) (cast i64 (load (.name X))))\n')
add('static-cell-field','(import "coil.primitive" :as primitive)\n(defstruct Cell [(p (ptr i64))])\n(def X (Cell :p (primitive/alloc-static i64 9)))\n(defn main [] (-> i64) (load (.p X)))\n')
add('var-static','(import "coil.var" :use [var-static])\n(def counter (var-static i64 (* 5 2)))\n(defn main [] (-> i64) (set counter (+ (get counter) 1)) (get counter))\n')
add('array-slice-identity','(def A [1 2 3])\n(defn view [] (-> (slice i64)) A)\n(defn main [] (-> i64) (if (= (data (view)) (data (view))) (get (view) 2) 0))\n')
add('fnptr-table','(import "coil.cc" :as cc)\n(defn twice [(x i64)] (-> i64) (* 2 x))\n(defn inc [(x i64)] (-> i64) (+ x 1))\n(def OPS [(fnptr-of twice) (fnptr-of inc)])\n(defn main [] (-> i64) (+ (call-ptr (get OPS 0) 5) (call-ptr (get OPS 1) 5)))\n')
add('struct-fnptr-array','(import "coil.cc" :as cc)\n(defn square [(x i64)] (-> i64) (* x x))\n(defstruct Op [(n i64) (f (fnptr (cc/C) [i64] i64)) (tbl (array i64 3))])\n(def OP (Op :tbl [7 8 9] :f (fnptr-of square) :n (+ 1 2)))\n(defn main [] (-> i64) (+ (.n OP) (call-ptr (.f OP) 4) (get (.tbl OP) 2)))\n')
add('string-def','(def GREETING "hello")\n(defn main [] (-> i64) (len GREETING))\n')
add('keyword-def','(def MODE :fast)\n(defn keyword-name [(k Keyword)] (-> (slice u8)) (match k (KeywordValue [name] name)))\n(defn main [] (-> i64) (len (keyword-name MODE)))\n')
add('tagged-sum','(defsum Greeting (Plain [(text (slice u8))]) (Tagged [(tag Keyword) (text (slice u8))]))\n(def TAGGED (Tagged :tag :loud :text "hi"))\n(defn main [] (-> i64) (match TAGGED (Tagged [tag text] (len text)) (Plain [text] 0)))\n')
add('reject-root-pointer','(import "coil.primitive" :as primitive)\n(defn mk [] (-> (ptr i64)) (primitive/cast (ptr i64) (primitive/alloc-heap i64)))\n(def P (mk))\n(defn main [] (-> i64) 3)\n')
add('reject-nested-field','(import "coil.primitive" :as primitive)\n(defstruct Box [(p (ptr i64))])\n(defstruct Outer [(n i64) (b Box)])\n(defn mk [] (-> Outer) (Outer :n 1 :b (Box :p (primitive/cast (ptr i64) (primitive/alloc-heap i64)))))\n(def P (mk))\n(defn main [] (-> i64) 3)\n')
add('reject-variant-field','(import "coil.primitive" :as primitive)\n(defsum S (A [(p (ptr i64))]) (B))\n(defn mk [] (-> S) (B))\n(def P (mk))\n(defn main [] (-> i64) 3)\n')
add('reject-computed-fnptr','(import "coil.cc" :as cc)\n(defn twice [(x i64)] (-> i64) (* 2 x))\n(defn mk [] (-> (fnptr (cc/C) [i64] i64)) (fnptr-of twice))\n(def F (mk))\n(defn main [] (-> i64) (call-ptr F 3))\n')
add('reject-computed-cstring','(defn cs [] (-> (ptr i8)) c"xy")\n(def C (cs))\n(defn main [] (-> i64) (cast i64 (load C)))\n')
add('reject-generic-pointer-holder','(import "coil.var" :use [Var var-static])\n(defn mk [] (-> (Var i64)) (var-static i64 5))\n(def V (mk))\n(defn main [] (-> i64) (get V))\n')
add('reject-def-reads-def','(def X [1 2 3])\n(def Y (: X (slice i64)))\n(defn main [] (-> i64) (get Y 2))\n')
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-static-definitions-',dir=args.output.parent.resolve()) as folder:
 folder=Path(folder)
 for case in cases:
  pair=[]
  for name,binary in [('reference',args.reference.resolve()),('rewrite',args.candidate.resolve())]:
   d=folder/(case['name']+'-'+name);d.mkdir();(d/'a.coil').write_text(case['text'])
   r=subprocess.run([str(binary),'run','a.coil'],cwd=d,env=E,capture_output=True,timeout=120)
   pair.append(dict(compiler=name,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode()))
  first=lambda o:(o['stderr'].splitlines() or [''])[0]
  match=pair[0]['exit']==pair[1]['exit'] and pair[0]['stdout']==pair[1]['stdout'] and first(pair[0])==first(pair[1])
  rows.append(dict(case=case,observations=pair,match=match));args.output.write_text(json.dumps(rows,indent=2))
  print(case['name'],match,[(o['exit'],first(o)[:90]) for o in pair],flush=True)
print(len(rows),'cases;',sum(r['match'] for r in rows),'match')
assert all(r['match'] for r in rows),[r['case']['name'] for r in rows if not r['match']]
