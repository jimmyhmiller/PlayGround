"""Compare native provider side effects across public test wrappers and child builds."""
from pathlib import Path
import argparse,os,subprocess,json,tempfile,shutil
p=argparse.ArgumentParser();p.add_argument("--reference",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--output",type=Path,required=True);options=p.parse_args()
out=options.output.resolve().parent;out.mkdir(parents=True,exist_ok=True);base=Path.cwd();env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
rows=[]
with tempfile.TemporaryDirectory(dir=out) as tmp:
 for name,args in [('file-list',['tests/a_test.coil','--list']),('file-no-run',['tests/a_test.coil','--no-run']),('project-no-run',['--no-run']),('file-invalid-filter',['tests/a_test.coil','--filter','']),('file-owned-output',['tests/a_test.coil','-o','own'])]:
  folder=Path(tmp)/name;observations=[]
  for label,exe in [('reference',options.reference),('candidate',options.candidate)]:
   if folder.exists():shutil.rmtree(folder)
   (folder/'tests').mkdir(parents=True)
   (folder/'Coil.toml').write_text('[package]\nname="app"\n[native-dependencies]\nnative={flags-command="echo visit >> calls; echo -lm"}\n')
   (folder/'tests/a_test.coil').write_text('(module app.a) (deftest answer (assert-eq 42 42))')
   r=subprocess.run([str(exe.resolve()),'test',*args],cwd=folder,env=env,capture_output=True,timeout=120)
   observations.append(dict(compiler=label,exit=r.returncode,calls=(folder/'calls').read_text() if (folder/'calls').exists() else '',stdout=r.stdout.decode(),stderr=r.stderr.decode()))
  a,b=observations;row=dict(name=name,args=args,observations=observations,exact=all(a[k]==b[k] for k in ['exit','calls','stdout','stderr']));rows.append(row);print(name,row['exact'],[(x['exit'],len(x['calls'].splitlines())) for x in observations],flush=True)
  options.output.write_text(json.dumps(rows,indent=2))

assert all(r["exact"] for r in rows), "provider contract mismatch; see raw observations"
