from pathlib import Path
import os,re,json,subprocess,argparse
# Compile-time values under a cross target (tests/fixtures/cross-constants):
# each fixture's wasm32 IR, -O0, must give main the same integer immediates
# under both compilers, and both must accept or refuse it alike.
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
fixtures=Path(__file__).parent/'fixtures/cross-constants'
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
def main_immediates(ir):
 body=re.search(r'^define[^\n]*@"?[\w.]*main"?\(\)[^\n]*\{\n(.*?)^\}',ir,re.M|re.S)
 return re.findall(r'\bi64 (-?\d+)',body.group(1)) if body else None
rows=[]
for source in sorted(fixtures.glob('*.coil')):
 pair=[]
 for name,binary in [('reference',args.reference.resolve()),('rewrite',args.candidate.resolve())]:
  r=subprocess.run([str(binary),'emit-ir',source.name,'--target','wasm32-unknown-unknown','-O0'],cwd=fixtures,env=E,capture_output=True,timeout=300)
  pair.append(dict(compiler=name,exit=r.returncode,immediates=main_immediates(r.stdout.decode()) if r.returncode==0 else None,stderr=r.stderr.decode()[:2000]))
 match=pair[0]['exit']==pair[1]['exit'] and pair[0]['immediates']==pair[1]['immediates']
 rows.append(dict(case=source.stem,observations=pair,match=match));args.output.write_text(json.dumps(rows,indent=2))
 print(source.stem,match,[(o['exit'],o['immediates']) for o in pair],flush=True)
print(len(rows),'cases;',sum(r['match'] for r in rows),'match')
assert all(r['match'] for r in rows),sorted(r['case'] for r in rows if not r['match'])
