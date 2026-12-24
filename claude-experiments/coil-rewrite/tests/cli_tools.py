"""Compare built-in balance/edit commands against the pinned original."""
from pathlib import Path
import argparse,json,os,stat,subprocess,tempfile
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
owned=tempfile.TemporaryDirectory(prefix='coil-edit-',dir=args.output.parent.resolve());base=Path(owned.name)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
clean='(defn f [] (-> i64)\n  1)\n';broken='(defn f [] (-> i64)\n  1\n';refusal='(a [b))\n';source='(module app)\n\n'+clean+'\n(defn g [] (-> i64)\n  2)\n';cases=[]
def add(name,command,argv,files=None,stdin='',env=None,modes=None,dirs=None,links=None,hardlinks=None):
 cases.append(dict(name=name,command=command,argv=argv,files=files or {},stdin=stdin,env=env or {},modes=modes or {},dirs=dirs or [],links=links or {},hardlinks=hardlinks or {}))
for command in ['balance','edit']:
 add(command+'-help',command,['--help']);add(command+'-short-help',command,['-h']);add(command+'-help-bad',command,['--wat','--help']);add(command+'-separator-help',command,['--','--help']);add(command+'-no-input',command,[]);add(command+'-unknown',command,['--wat'])
 add(command+'-invalid-manifest-help',command,['--help'],{'Coil.toml':'[package]\nwat=true\n'})
 add(command+'-pointer-help',command,['--help'],{'Coil.toml':'[project]\npath="missing"\n'})
 add(command+'-profile-no-project',command,['--profile','bad','--help'])
 add(command+'-unit-missing-help',command,['--unit','missing','--help'])
 add(command+'-reader-artifact-missing',command,['--reader-artifact'])
 add(command+'-macro-limit-bad',command,['--macro-expansion-limit','0','--help'])
for label,text in [('clean',clean),('missing',broken),('stray',clean+')\n'),('refused',refusal),('unterminated','(a "unterminated\n'),('empty',''),('crlf',broken.replace('\n','\r\n')),('unicode','(defn λ []\n  "🟩"\n'),('boundary','(a\n  (b)\n(c)\n')]:
 for flags in [[],['--check'],['--write'],['--strict'],['--strict','--write']]:
  add('balance-'+label+'-'+'-'.join(flags),'balance',[*flags,'a.coil'],{'a.coil':text})
add('balance-multi-check','balance',['--check','a.coil','b.coil'],{'a.coil':broken,'b.coil':refusal})
add('balance-multi-write','balance',['--write','a.coil','b.coil'],{'a.coil':broken,'b.coil':broken})
add('balance-missing-stops','balance',['--write','a.coil','missing.coil','b.coil'],{'a.coil':broken,'b.coil':broken})
add('balance-directory-continues','balance',['--write','dir','a.coil'],{'a.coil':broken},dirs=['dir'])
add('balance-validate-first','balance',['--write','a.coil','--wat'],{'a.coil':broken})
add('balance-stdin-is-not-input','balance',['-'],stdin=broken)
add('balance-check-write','balance',['--check','--write','a.coil'],{'a.coil':broken})
add('balance-readonly','balance',['--write','a.coil'],{'a.coil':broken},modes={'a.coil':0o444})
add('balance-symlink','balance',['--write','alias.coil'],{'a.coil':broken},links={'alias.coil':'a.coil'})
add('balance-hardlink','balance',['--write','alias.coil'],{'a.coil':broken},hardlinks={'alias.coil':'a.coil'})
add('balance-stats','balance',['--stats'])
for flag in ['--replace','--insert-before','--insert-after','--delete','--show','--list']:
 for write in [False,True]:
  add('edit-'+flag+'-'+str(write),'edit',['a.coil','--form','defn f',flag,*(['--write'] if write else [])],{'a.coil':source},stdin='(defn replacement [] 42)\n')
add('edit-default-replace','edit',['a.coil','--form','defn f'],{'a.coil':source},stdin='(defn f [] 42)')
add('edit-empty-replacement','edit',['--write','a.coil','--form','defn f'],{'a.coil':source})
add('edit-incomplete-replacement','edit',['--write','a.coil','--form','defn f'],{'a.coil':source},stdin='(defn f [] 42')
add('edit-many-replacements','edit',['--write','a.coil','--form','defn f'],{'a.coil':source},stdin='(defn a [] 1)\n(defn b [] 2)\n')
add('edit-ambiguous','edit',['a.coil','--form','defn','--show'],{'a.coil':source})
add('edit-not-found','edit',['a.coil','--form','defn missing','--show'],{'a.coil':source})
add('edit-list-no-address','edit',['a.coil','--list'],{'a.coil':source})
add('edit-list-empty','edit',['a.coil','--list'],{'a.coil':''})
add('edit-no-address','edit',['a.coil','--show'],{'a.coil':source})
add('edit-missing-address','edit',['a.coil','--form'],{'a.coil':source})
add('edit-missing-parent','edit',['a.coil','--in'],{'a.coil':source})
add('edit-two-files','edit',['a.coil','b.coil','--form','defn f','--show'],{'a.coil':source,'b.coil':source})
add('edit-directory','edit',['dir','--list'],dirs=['dir'])
add('edit-missing-file','edit',['missing.coil','--list'])
add('edit-unbalanced','edit',['a.coil','--list'],{'a.coil':broken})
add('edit-validate-first','edit',['a.coil','--write','--form','defn f','--wat'],{'a.coil':source},stdin='(defn replacement [] 42)')
add('edit-readonly','edit',['a.coil','--write','--form','defn f','--delete'],{'a.coil':source},modes={'a.coil':0o444})
add('edit-symlink','edit',['alias.coil','--write','--form','defn f','--delete'],{'a.coil':source},links={'alias.coil':'a.coil'})
add('edit-hardlink','edit',['alias.coil','--write','--form','defn f','--delete'],{'a.coil':source},hardlinks={'alias.coil':'a.coil'})
nested='(impl Show Point\n  (show [(self Point)] 1)\n  (other [] 2))\n'
for operation in ['--show','--list','--replace','--delete','--insert-before','--insert-after']:
 add('edit-nested-'+operation,'edit',['a.coil','--in','impl Show Point','--form','show',operation,'--write'],{'a.coil':nested},stdin='(show [(self Point)] 42)')
add('edit-nested-not-found','edit',['a.coil','--in','impl Missing Point','--form','show','--show'],{'a.coil':nested})
add('edit-nested-ambiguous','edit',['a.coil','--in','impl Show Point','--form','show','--show'],{'a.coil':nested+nested})
add('edit-nested-structured','edit',['a.coil','--in','impl [T] Show (Box T)','--form','show','--show'],{'a.coil':'(impl [T] Show (Box T) (show [] 1))'})
add('edit-nested-two-levels','edit',['a.coil','--in','outer','--in','inner','--form','defn f','--show'],{'a.coil':'(outer (inner (defn f [] 1)))'})
add('edit-crlf','edit',['a.coil','--form','defn f','--delete','--write'],{'a.coil':source.replace('\n','\r\n')})
add('edit-unicode','edit',['a.coil','--form','defn λ','--replace','--write'],{'a.coil':'(defn λ [] "🟩")\n'},stdin='(defn λ [] "🐍")\n')

add('balance-stats-after-file','balance',['--stats','a.coil'],{'a.coil':clean})
add('balance-stats-check-refusal','balance',['--stats','--check','a.coil'],{'a.coil':refusal})
add('balance-stats-missing-file','balance',['--stats','missing.coil'])
add('edit-show-write-clean-mtime','edit',['a.coil','--show','--write','--form','defn f'],{'a.coil':clean})

def snapshot(folder):
 out={}
 for f in sorted(folder.rglob('*')):
  if f.is_symlink():out[str(f.relative_to(folder))]={'symlink':os.readlink(f)}
  elif f.is_file():out[str(f.relative_to(folder))]={'bytes':f.read_bytes().hex(),'mode':stat.S_IMODE(f.stat().st_mode),'links':f.stat().st_nlink}
 return out
rows=[]
for case in cases:
 folder=base/case['name'];pair=[]
 for label,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
  if folder.exists():
   import shutil;shutil.rmtree(folder)
  folder.mkdir()
  for name,text in case['files'].items():f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(text.encode())
  for name in case['dirs']:(folder/name).mkdir(parents=True,exist_ok=True)
  for name,target in case['links'].items():(folder/name).symlink_to(target)
  for name,target in case['hardlinks'].items():os.link(folder/target,folder/name)
  for name,mode in case['modes'].items():(folder/name).chmod(mode)
  before=snapshot(folder);times={str(f.relative_to(folder)):f.stat().st_mtime_ns for f in folder.rglob('*') if f.is_file() and not f.is_symlink()}
  r=subprocess.run([str(binary),case['command'],*case['argv']],input=case['stdin'].encode(),cwd=folder,env={**E,**case['env']},capture_output=True,timeout=20)
  after=snapshot(folder);unchanged={name:(folder/name).stat().st_mtime_ns==t for name,t in times.items() if (folder/name).exists()}
  pair.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),before=before,after=after,mtime_unchanged=unchanged))
 row=dict(case=case,observations=pair,matches=all(pair[0][k]==pair[1][k] for k in ['exit','stdout','stderr','after','mtime_unchanged']));rows.append(row);args.output.write_text(json.dumps(rows,indent=2,ensure_ascii=False));print(case['name'],row['matches'],flush=True)
assert all(r['matches'] for r in rows),[r['case']['name'] for r in rows if not r['matches']]
print(len(rows),'exact balance/edit CLI comparisons passed')
