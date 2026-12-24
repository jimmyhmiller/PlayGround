"""The installed compiler SDK participates in ordinary library source discovery."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for name in ['reference','candidate','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
rows=[]
with tempfile.TemporaryDirectory(prefix='cli-sdk-') as temp:
 cwd=Path(temp).resolve()
 (cwd/'main.coil').write_text('(module app) (import "coil.compiler.stdlib_manifest" :as library) (defn main [] (-> i64) (if (= (library/stdlib-file-for-namespace "coil.alloc") "alloc.coil") 42 7))')
 for command,args,status in [('check',[],0),('run',[],42),('build',['-o','program','--quiet'],0)]:
  row=dict(command=command)
  expected=dict(exit=status,stdout='',stderr='')
  if command=='build':expected['program']=dict(exit=42,stdout='',stderr='')
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   artifact=cwd/'program'
   if artifact.exists():artifact.unlink()
   q=subprocess.run([str(binary.resolve()),command,'main.coil',*args],cwd=cwd,env=E,capture_output=True,text=True,timeout=120)
   result=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(cwd),'<cwd>'))
   if command=='build' and artifact.exists():
    q=subprocess.run([str(artifact)],cwd=cwd,env=E,capture_output=True,text=True,timeout=20);result['program']=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)
   row[label]=result
  row['exact']=row['reference']==row['candidate'];rows.append(row);a.output.write_text(json.dumps(rows,indent=2)+'\n')
  for label in ['reference','candidate']:assert row[label]==expected,(label,row,expected)
print(len(rows),'exact SDK import contracts')
