"""Compare discarded block typing, nested pattern lowering, and executed effects."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile,shutil
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);o=p.parse_args();o.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
prefix='(module app.main) (extern puts [(ptr i8)] (-> i32)) (defsum Choice (A) (B)) (defstruct Token [(value i64)]) (defsum Reason (Inner [(owner u32) (site u32) (callee u32)]) (Other)) (defsum Outcome [T E] (Left [(value T)]) (Right [(error E)])) (defn nothing [] (-> void) (puts c"V")) (defn number [] (-> i64) (puts c"N") 7) '
cases=[]
for transfer in [False,True]:
 for choice in ['A','B']:
  value='(match ('+choice+') (A [] (nothing)) (B [] (number)))';expr='(block :done '+('(break :done '+value+')' if transfer else value)+') 42';cases.append(('discarded-'+('break' if transfer else 'fallthrough')+'-'+choice,expr,0,42,('V' if choice=='A' else 'N')+'\n'))
value='(match (Right [Token Reason] (Inner 1 2 3)) (Left [body] (let [(mut owned) body] (nothing))) (Right [(Inner [owner site callee])] (number)) (_ (number)))'
cases.append(('nested-result-pattern',value+' 42',0,42,'N\n'))
cases.append(('typed-discarded-constructor','(block :done (Right [i64 u8] 255)) 42',0,42,''))
for transfer in ['true','false']:
 for branch,other in [('Right 5','Left [i64 i64] 1'),('Left 1','Right [i64 i64] 5')]:
  expr='(block :out (do (if '+transfer+' (break :out ('+branch+')) 0) ('+other+'))) 42'
  cases.append(('discarded-generic-needs-explicit-types-'+transfer+'-'+branch.split()[0],expr,1,None,None))
for name,expr in [
 ('required-block-binding','(let [value (block :done (match (A) (A [] (nothing)) (B [] (number))))] 42)'),
 ('required-block-return','(block :done (match (A) (A [] (nothing)) (B [] (number))))'),
 ('unbound-discarded-constructor','(block :done (Right 5)) 42'),
 ('unbound-discarded-transfer','(block :done (break :done (Right 5))) 42'),
 ('discarded-constructor-range-error','(block :done (Right [i64 u8] 256)) 42'),
 ('discarded-transfer-range-error','(block :done (break :done (Right [i64 u8] 256))) 42')]:cases.append((name,expr,1,None,None))
rows=[]
with tempfile.TemporaryDirectory(prefix='ignored-blocks-',dir=o.output.parent.resolve()) as tmp:
 for name,expr,exit,run,stdout in cases:
  folder=Path(tmp)/name;pair=[]
  for label,binary in [('reference',o.reference.resolve()),('candidate',o.candidate.resolve())]:
   if folder.exists():shutil.rmtree(folder)
   folder.mkdir();(folder/'main.coil').write_text(prefix+'(defn main [] (-> i64) '+expr+')')
   r=subprocess.run([str(binary),'build','main.coil','-o','program','--quiet'],cwd=folder,env=E,capture_output=True,timeout=120);executed=subprocess.run([str(folder/'program')],cwd=folder,env=E,capture_output=True,timeout=10) if r.returncode==0 else None
   value=dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),run=executed.returncode if executed else None,run_stdout=executed.stdout.decode() if executed else None,run_stderr=executed.stderr.decode() if executed else None);value['conforms']=value['exit']==exit and value['run']==run and value['run_stdout']==stdout and (not executed or value['run_stderr']=='');pair.append(value)
  row=dict(name=name,source=prefix+'(defn main [] (-> i64) '+expr+')',expected=dict(exit=exit,run=run,stdout=stdout),observations=pair,outcome_match=all(v['conforms'] for v in pair));rows.append(row);o.output.write_text(json.dumps(rows,indent=2)+'\n');print(name,[(v['exit'],v['run'],v['run_stdout'],v['conforms']) for v in pair],flush=True)
assert all(r['observations'][0]['conforms'] for r in rows),'reference contract differs from expectation'
assert all(r['outcome_match'] for r in rows),'discarded block compatibility gap remains'
