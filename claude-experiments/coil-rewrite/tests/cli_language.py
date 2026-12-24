from pathlib import Path
import os,json,subprocess,tempfile,argparse
# Each fixtures/language/*.coil program runs under both compilers. Exit status
# and stdout must match, and so must the first stderr line when the reference
# reports an error. known-gaps.json names the cases still expected to differ.
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
fixtures=Path(__file__).parent/'fixtures/language'
gaps=json.loads((fixtures/'known-gaps.json').read_text())
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-language-',dir=args.output.parent.resolve()) as folder:
 folder=Path(folder)
 for source in sorted(fixtures.glob('*.coil')):
  pair=[]
  for name,binary in [('reference',args.reference.resolve()),('rewrite',args.candidate.resolve())]:
   d=folder/(source.stem+'-'+name);d.mkdir();(d/'a.coil').write_text(source.read_text())
   r=subprocess.run([str(binary),'run','a.coil'],cwd=d,env=E,capture_output=True,timeout=120)
   pair.append(dict(compiler=name,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode()))
  first=lambda o:(o['stderr'].splitlines() or [''])[0]
  match=pair[0]['exit']==pair[1]['exit'] and pair[0]['stdout']==pair[1]['stdout'] and first(pair[0])==first(pair[1])
  rows.append(dict(case=source.stem,observations=pair,match=match));args.output.write_text(json.dumps(rows,indent=2))
  print(source.stem,match,[(o['exit'],first(o)[:90]) for o in pair],flush=True)
print(len(rows),'cases;',sum(r['match'] for r in rows),'match;',len(gaps),'known gaps')
assert {r['case'] for r in rows if not r['match']} == set(gaps),sorted({r['case'] for r in rows if not r['match']} ^ set(gaps))
