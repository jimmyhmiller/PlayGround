"""Compare test command behavior with a pinned compiler, retaining every raw gap.
This is a functional inventory; it is not performance or full-compatibility acceptance.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,stat,subprocess,tempfile
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=Path,default=Path(__file__).parent/'fixtures/cli/test_cases.json');p.add_argument('--name',default='');p.add_argument('--require-exact',action='store_true');args=p.parse_args()
cases=[x for x in json.loads(args.cases.read_text()) if args.name in x['name']];assert cases,'no matching cases'
output=args.output.resolve();output.parent.mkdir(parents=True,exist_ok=True);env={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};env.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
compilers=[('reference',args.reference.resolve()),('candidate',args.candidate.resolve())];rows=[]
def state(folder):return {str(p.relative_to(folder)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mode':stat.S_IMODE(p.stat().st_mode)} for p in sorted(folder.rglob('*')) if p.is_file()}
with tempfile.TemporaryDirectory(prefix='coil-test-contract-',dir=output.parent) as temporary:
 for case in cases:
  folder=Path(temporary)/case['name'];observations=[]
  for label,compiler in compilers:
   if folder.exists():shutil.rmtree(folder)
   folder.mkdir()
   for name,text in case['files'].items():f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(text.encode())
   before=state(folder);r=subprocess.run([str(compiler),'test',*case['args']],cwd=folder,env=env,capture_output=True,timeout=90);after=state(folder)
   observations.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),changed_inputs=[name for name,value in before.items() if after.get(name)!=value],outputs={name:value for name,value in after.items() if name not in before}))
  a,b=observations;outcome=all(a[k]==b[k] for k in ('exit','changed_inputs','outputs'));exact=outcome and all(a[k]==b[k] for k in ('stdout','stderr'));rows.append(dict(case=case,observations=observations,outcome_match=outcome,observable_match=exact));output.write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],a['exit'],b['exit'],outcome,exact,flush=True)
print(len(rows),'cases;',sum(x['outcome_match'] for x in rows),'outcome matches;',sum(x['observable_match'] for x in rows),'exact matches')
assert all(x['outcome_match'] for x in rows),[x['case']['name'] for x in rows if not x['outcome_match']]
if args.require_exact:assert all(x['observable_match'] for x in rows),[x['case']['name'] for x in rows if not x['observable_match']]
