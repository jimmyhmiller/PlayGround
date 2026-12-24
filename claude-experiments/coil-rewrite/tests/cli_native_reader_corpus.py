"""Strict public CLI contracts over the pinned original's reader examples."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,tempfile
p=argparse.ArgumentParser()
for k in ['reference','candidate','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')}
E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
rows=[]
with tempfile.TemporaryDirectory(prefix='reader-corpus-',dir=a.output.parent.resolve()) as temp:
 fixture=Path(temp)/'fixtures'
 shutil.copytree(Path(__file__).resolve().parent/'fixtures/native-readers',fixture)
 cases=[
  ('brainfuck-hello',['run','tests/readers/hello.bf','--use','rd.brainfuck'],fixture,'',0,'Hello World!\n',''),
  ('brainfuck-echo-status',['run','tests/readers/echo_underflow.bf','--use','rd.brainfuck'],fixture,'reader metaprogram\n',3,'reader metaprogram\n',''),
  ('brainfuck-error',['check','tests/readers/unmatched_open.bf','--use','rd.brainfuck'],fixture,'',1,'',"error: brainfuck reader: unmatched '[' in tests/readers/unmatched_open.bf at byte 1\n"),
  ('json-project',['run'],fixture/'tests/readers/json_project','',48,'','')]
 for name,command,cwd,stdin,status,stdout,stderr in cases:
  row=dict(case=name)
  env={**E,'COIL_NAMESPACE_ROOTS':str(fixture)} if name.startswith('brainfuck') else E
  for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
   q=subprocess.run([str(binary.resolve()),*command],cwd=cwd,env=env,input=stdin,capture_output=True,text=True,timeout=120)
   row[label]=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr.replace(str(fixture),'<corpus>'))
  expected=dict(exit=status,stdout=stdout,stderr=stderr)
  row['exact']=row['reference']==row['candidate'];rows.append(row)
  a.output.write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
  assert row['reference']==expected,('original contract',row)
  assert row['candidate']==expected,('rewrite contract',row)
print(len(rows),'exact reader corpus contracts passed')
