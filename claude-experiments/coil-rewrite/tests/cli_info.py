"""Public information commands, dispatch, and executable sidecar ownership."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile
p=argparse.ArgumentParser()
for name in ['reference','candidate','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E['PATH']='/opt/homebrew/opt/llvm/bin:'+E['PATH']
rows=[]
def save():a.output.write_text(json.dumps(rows,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='cli-info-') as temporary:
 root=Path(temporary).resolve();cwd=root/'cwd';cwd.mkdir();binaries={}
 for label,binary in [('reference',a.reference),('candidate',a.candidate)]:
  prefix=root/label;(prefix/'bin').mkdir(parents=True);command=prefix/'bin/coil'
  os.link(binary.resolve(),command);binaries[label]=command
 def run(name,args,stamp=None,expected=None):
  row=dict(case=name,argv=args)
  for label,command in binaries.items():
   sidecar=Path(str(command)+'.toolchain')
   if sidecar.exists():sidecar.unlink()
   if stamp is not None:sidecar.write_text(stamp)
   q=subprocess.run([str(command),*args],cwd=cwd,env=E,input='',capture_output=True,text=True,timeout=20)
   row[label]={k:v.replace(str(command),'<compiler>').replace(str(command.parent.parent),'<prefix>').replace(str(cwd),'<cwd>') for k,v in [('stdout',q.stdout),('stderr',q.stderr)]};row[label]['exit']=q.returncode
  row['exact']=row['reference']==row['candidate'];rows.append(row);save()
  if expected is not None:assert row['reference']==expected,('original contract',row,expected)
  assert row['exact'],row
 for args in [[],['--help'],['-h'],['help'],['help','fmt'],['unknown'],['unknown','--help'],['unknown','--','--help']]:run('dispatch-'+repr(args),args)
 for command in ['build','run','check','test','fmt','lint','balance','edit','build-provider','build-unit','build-lint-profile','build-ct-unit','doc','namespace','namespaces','cheatsheet','guide','cimport','repl','fuzz','verify','new','install','emit-obj','cheader','update']:
  run('help-'+command,[command,'--help'])
 for flag in ['version','--version','-V']:
  for name,stamp,version in [
   ('unstamped',None,'coil 0.1.0\n'),
   ('no-commit','date 2026-10-25\ndirty\n','coil 0.1.0\n'),
   ('short','commit abc\n','coil 0.1.0 (commit abc)\n'),
   ('dated','commit 0123456789abcdef\ndate 2026-10-25T12:34:56\ndirty\n','coil 0.1.0 (commit 0123456789ab, 2026-10-25, dirty)\n'),
   ('last-record','commit old\ncommit new\ndate 2026\n','coil 0.1.0 (commit new, 2026)\n')]:
   run(flag+'-'+name,[flag],stamp=stamp,expected=dict(exit=0,stdout=version,stderr=''))
 run('stdlib-missing',['--print-stdlib-path'])
 for sub in ['doc','namespace']:
  for namespace in ['coil.core','coil.arraylist','coil.compiler.stdlib_manifest']:
   run('missing-library-'+sub+'-'+namespace,[sub,namespace])
 # Both binaries see the same installed library. The command reports its own
 # prefix, never the compiler from which its library symlink was obtained.
 library=a.reference.resolve().parent.parent/'lib/coil'
 for command in binaries.values():
  lib=command.parent.parent/'lib';lib.mkdir();(lib/'coil').symlink_to(library)
 run('stdlib-installed',['--print-stdlib-path'],expected=dict(exit=0,stdout='<prefix>/lib/coil/stdlib\n',stderr=''))
 for command in binaries.values():
  library_link=command.parent.parent/'lib/coil';library_link.unlink();(library_link/'stdlib').mkdir(parents=True)
 for namespace in ['coil.core','coil.arraylist']:
  run('incomplete-library-'+namespace,['doc',namespace])
print(len(rows),'exact information-command contracts')
