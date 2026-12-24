"""Compare literal CLI output bytes and filesystem effects with a pinned reference.

Decode bytes directly so subprocess universal-newline conversion cannot hide a
CRLF difference. Each pair uses the same fresh, tool-owned case directory.
"""
from pathlib import Path
import subprocess,os,json,shutil,stat,argparse,tempfile,sys
p=argparse.ArgumentParser(description='Compare formatter CLI results and file effects against a pinned original compiler.');p.add_argument('--candidate',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--load-library',type=Path);p.add_argument('--output',default='build/fmt-cli-results.json');args=p.parse_args()
output=Path(args.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
owned=tempfile.TemporaryDirectory(prefix='coil-fmt-',dir=output.parent)
base=Path(owned.name);ref=args.reference.resolve()
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
raw='(defn main [] (-> i64) (+ 40 2))';clean='(defn main [] (-> i64)\n  (+ 40 2))\n';cases=[]
def add(name,argv,files=None,stdin='',env=None,links=None,dirs=None,modes=None,hardlinks=None):cases.append(dict(name=name,argv=argv,files=files or {},stdin=stdin,env=env or {},links=links or {},dirs=dirs or [],modes=modes or {},hardlinks=hardlinks or {}))
add('help',['--help']);add('help-overrides-bad',['--wat','--help']);add('help-after-separator',['--','--help']);add('stdin',['-'],stdin=raw);add('stdin-check',['--check','-'],stdin=raw);add('stdin-check-clean',['-','--check'],stdin=clean);add('stdin-write',['--write','-'],stdin=raw);add('stdin-both',['--check','--write','-'],stdin=raw);add('width',['--width','20','-'],stdin=raw);add('width-plus',['--width','+40','-'],stdin=raw);add('width-zero',['--width','0','-']);add('width-negative',['--width','-2','-']);add('width-missing',['--width']);add('width-bad',['--width','wat','-']);add('width-huge',['--width','999999999999999999999999999999','-']);add('width-equals',['--width=40','-']);add('unknown',['--wat']);add('no-input',[])
add('file',['a.coil'],{'a.coil':raw});add('multi-print',['a.coil','b.coil'],{'a.coil':raw,'b.coil':'(defn f [] 1)'});add('multi-flags',['a.coil','--width','40','b.coil','--check'],{'a.coil':raw,'b.coil':'(defn f [] 1)'});add('multi-write',['--write','a.coil','b.coil'],{'a.coil':raw,'b.coil':'(defn f [] 1)'});add('both-file',['--write','a.coil','--check'],{'a.coil':raw});add('clean-write',['--write','a.coil'],{'a.coil':clean});add('validate-flags-first',['--write','a.coil','--wat'],{'a.coil':raw});add('missing',['missing.coil']);add('missing-write',['--write','missing.coil']);add('missing-stops',['--write','a.coil','missing.coil','b.coil'],{'a.coil':raw,'b.coil':raw});add('directory-continues',['--write','dir','a.coil'],{'a.coil':raw},dirs=['dir']);add('readonly',['--write','a.coil'],{'a.coil':raw},modes={'a.coil':0o444});add('symlink',['--write','link.coil'],{'target.coil':raw},links={'link.coil':'target.coil'});add('file-and-stdin',['a.coil','-'],{'a.coil':raw},stdin='(defn stdin [] 3)')
manifest='[package]\nname="demo"\nentry="src/main.coil"\n'
add('project-default',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'tests/a.coil':'(deftest sample (assert true))','build/generated.coil':raw})
add('project-write',['--write'],{'Coil.toml':manifest,'src/main.coil':raw,'tests/a.coil':'(deftest sample (assert true))','build/generated.coil':raw})
for label,roots in [('empty',''),('different','outside')]:
 add('project-inherited-'+label+'-namespace-roots',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'outside/unselected.coil':raw},env={'COIL_NAMESPACE_ROOTS':roots})
add('project-roots',['--check'],{'Coil.toml':manifest+'source-roots=["code"]\nexclude=["code/skip*"]\n','src/main.coil':raw,'code/a.coil':raw,'code/skip.coil':raw,'code/.hidden.coil':raw,'code/.hidden/inside.coil':raw,'code/data.txt':'unchanged'})
add('project-overlap',['--check'],{'Coil.toml':manifest+'source-roots=["src", "src/sub", "src"]\n','src/main.coil':raw,'src/sub/a.coil':raw})
add('project-file-root',['--check'],{'Coil.toml':'[package]\nname="demo"\nsource-roots=["one.coil", "one.coil"]\n','one.coil':raw})
add('project-child-symlinks',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'outside/a.coil':raw},links={'src/link.coil':'../outside/a.coil','src/link-dir':'../outside'})
add('project-root-symlink',['--check'],{'Coil.toml':'[package]\nname="demo"\nsource-roots=["source"]\n','actual/main.coil':raw},links={'source':'actual'})
add('project-exclude-env',['--check'],{'Coil.toml':manifest+'exclude=["src/skip.coil"]\n','src/main.coil':raw,'src/skip.coil':raw},env={'COIL_NAMESPACE_EXCLUDES':''})
add('project-readers',['--check'],{'Coil.toml':manifest+'[readers]\n".foo"="demo.reader"\n','src/main.coil':raw,'src/guest.foo':'(guest form)'})
add('project-readers-env',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'src/guest.foo':'(guest form)'},env={'COIL_READERS':'.foo=demo.reader'})
add('project-invalid',['--check'],{'Coil.toml':'[package]\nwat=true\n','src/main.coil':raw})
add('project-empty',['--check'],{'Coil.toml':''})
redirect='[project]\npath="inner"\n'
add('redirect',['--check'],{'Coil.toml':redirect,'inner/Coil.toml':manifest,'inner/src/main.coil':raw})
add('redirect-explicit',['--check','a.coil'],{'Coil.toml':redirect,'inner/Coil.toml':manifest,'inner/src/main.coil':raw,'a.coil':raw})
add('redirect-stdin',['-'],{'Coil.toml':redirect,'inner/Coil.toml':manifest},stdin=raw)
add('redirect-missing',['--check'],{'Coil.toml':redirect})
add('redirect-chain',['--check'],{'Coil.toml':redirect,'inner/Coil.toml':'[project]\npath="again"\n','inner/again/Coil.toml':manifest})
ws='[workspace]\nname="demo"\nmembers=["packages/*"]\n'
add('workspace',['--check'],{'Coil.toml':ws,'packages/a/Coil.toml':'[package]\nname="demo.a"\nentry="src/main.coil"\n','packages/a/src/main.coil':'(module demo.a.main) '+raw,'packages/b/Coil.toml':'[package]\nname="demo.b"\n','packages/b/src/lib.coil':'(module demo.b.lib) (defn f [] 1)','tests/root.coil':'(deftest sample (assert true))'})

add('empty-file-write',['--write','empty.coil'],{'empty.coil':''})
add('repeated-stdin',['-','-'],stdin=raw)
add('read-only-continues',['--write','a.coil','b.coil'],{'a.coil':raw,'b.coil':raw},modes={'a.coil':0o444})
add('help-invalid-project',['--help'],{'Coil.toml':'[package]\nwat=true\n'})
add('help-missing-width',['--width','--help'])
add('help-missing-redirect',['--help'],{'Coil.toml':redirect})
add('project-directory-positional',['.'],{'Coil.toml':manifest,'src/main.coil':raw})
add('project-comments-only',['--check'],{'Coil.toml':'# comments\n','a.coil':raw})
add('project-reader-empty',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'src/guest.foo':'(guest form)'},env={'COIL_READERS':'.foo='})
add('project-reader-longest-mask',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'src/guest.long.foo':'(guest form)','src/guest.foo':'(guest form)'},env={'COIL_READERS':'.foo=demo.reader\n.long.foo='})
add('project-reader-duplicate',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'src/guest.foo':'(guest form)'},env={'COIL_READERS':'.foo=\n.foo=demo.reader'})
add('project-reader-extra-equals',['--check'],{'Coil.toml':manifest,'src/main.coil':raw,'src/guest.foo':'(guest form)'},env={'COIL_READERS':'.foo=demo=reader'})
for name,flags in [('profile',['--profile','bad']),('meta',['--meta-opt=9']),('unit',['--unit','missing']),('reader-artifact',['--reader-artifact','missing']),('target',['--target','bad']),('optimization',['-O9']),('backend',['--backend','bad']),('macro-debug',['--macro-debug=wat'])]:
 add('global-'+name,flags)

add('profile-help',['--profile','bad','--help'])
add('profile-separator',['--','--profile','bad'])
add('profile-env',['--profile','bad'],env={'COIL_NAMESPACE_ROOTS':''})
add('profile-project',['--profile','bad'],{'Coil.toml':manifest})
add('profile-empty-manifest',['--profile','bad'],{'Coil.toml':''})

unit_library='units/sample/unit'+('.so' if sys.platform.startswith('linux') else '.dylib')
unit={'units/sample/interface.coil':'(module unit.sample)\n','units/sample/unit.o':''}
key='compiler\narm64-macos\n2\nbackend llvm\n'
add('unit-valid',['--unit','units/sample','--help'],unit)
add('unit-valid-fmt',['--unit','units/sample','-'],unit,stdin=raw)
add('unit-valid-key',['--unit','units/sample','--help'],{**unit,'units/sample/unit.key':key})
add('unit-missing-option',['--unit'])
add('unit-missing-interface',['--unit','units/sample'],{'units/sample/unit.o':''})
add('unit-missing-object',['--unit','units/sample'],{'units/sample/interface.coil':'(module unit.sample)'})
add('unit-malformed-interface',['--unit','units/sample'],{**unit,'units/sample/interface.coil':'(module unit.sample'})
add('unit-empty-interface',['--unit','units/sample'],{**unit,'units/sample/interface.coil':''})
add('unit-no-module',['--unit','units/sample'],{**unit,'units/sample/interface.coil':'(defn f [] 1)'})
add('unit-malformed-module',['--unit','units/sample'],{**unit,'units/sample/interface.coil':'(module 42)'})
add('unit-first-module',['--unit','units/sample','--help'],{**unit,'units/sample/interface.coil':'(module) (module unit.sample)'})
add('unit-vector-module',['--unit','units/sample'],{**unit,'units/sample/interface.coil':'[module unit.sample]'})
add('unit-nested-module',['--unit','units/sample'],{**unit,'units/sample/interface.coil':'((module unit.sample))'})
add('unit-old-key',['--unit','units/sample'],{**unit,'units/sample/unit.key':'compiler\narm64-macos\n2\n'})
add('unit-other-backend',['--unit','units/sample'],{**unit,'units/sample/unit.key':key.replace('backend llvm','backend arm64')})
add('unit-backend-selected',['--backend','arm64','--unit','units/sample','--help'],{**unit,'units/sample/unit.key':key.replace('backend llvm','backend arm64')})
add('unit-key-last-wins',['--unit','units/sample','--help'],{**unit,'units/sample/unit.key':key+'backend arm64\nbackend llvm\n'})
add('unit-help-missing',['--unit','missing','--help'])
add('unit-after-separator',['--','--unit','missing'])
add('unit-env-missing',['--help'],env={'COIL_UNITS':'missing'})
add('unit-env-valid',['--help'],unit,env={'COIL_UNITS':'units/sample'})
add('unit-env-mismatch',['--help'],{**unit,'units/sample/unit.key':key.replace('backend llvm','backend arm64')},env={'COIL_UNITS':'units/sample'})
add('unit-env-old-key',['--help'],{**unit,'units/sample/unit.key':'old'},env={'COIL_UNITS':'units/sample'})
add('unit-env-malformed',['--help'],{**unit,'units/sample/interface.coil':'('},env={'COIL_UNITS':'units/sample'})
add('unit-bad-dylib',['--unit','units/sample','--help'],{**unit,unit_library:'not a dynamic library'})
if args.load_library:
 add('unit-valid-dylib',['--unit','units/sample','--help'],unit,links={unit_library:str(args.load_library.resolve())})
for flag in ['--reader-artifact','--trace-macro','--macro-expansion-limit','--profile','--backend','--target']:
 add('missing-value-'+flag[2:],[flag])
add('reader-artifact-duplicate',['--reader-artifact','a','--reader-artifact','b','--help'])
add('macro-limit-zero',['--macro-expansion-limit','0','--help'])
add('macro-limit-bad',['--macro-expansion-limit','bad','--help'])
add('macro-limit-positive',['--macro-expansion-limit','+12','--help'])
add('macro-trace-missing-before-help',['--trace-macro','--help'])

add('unit-interface-directory',['--unit','units/sample','--help'],{'units/sample/unit.o':''},dirs=['units/sample/interface.coil'])
add('inherited-test-environment',['--check'],{'Coil.toml':manifest,'src/main.coil':raw},env={'COIL_TEST_CHILD':'1','COIL_NAMESPACE_EXCLUDES':'main.coil','COIL_UNITS':'missing','COIL_NAMESPACE_ROOTS':'parent'})

goldens=Path(__file__).resolve().parent/'fixtures'/'formatter'
for name in ['layout','vertical_spacing']:
 add('golden-'+name,['-'],stdin=(goldens/(name+'_input.coil')).read_text())
 add('golden-fixpoint-'+name,['--check','-'],stdin=(goldens/(name+'_expected.coil')).read_text())

add('hardlink-write',['--write','alias.coil'],{'a.coil':raw},hardlinks={'alias.coil':'a.coil'})

add('crlf-file',['a.coil'],{'a.coil':raw+'\r\n'})
add('crlf-stdin',['-'],stdin='(defn f [] (-> i64)\r\n  1)\r\n')

def snapshot(folder):
 out={}
 for f in sorted(folder.rglob('*')):
  if f.is_symlink():out[str(f.relative_to(folder))]={'symlink':os.readlink(f)}
  elif f.is_file():out[str(f.relative_to(folder))]={'text':f.read_bytes().decode('utf-8'),'mode':stat.S_IMODE(f.stat().st_mode),'links':f.stat().st_nlink}
 return out
rows=[]
for case in cases:
 folder=base/case['name'];pair=[]
 for label,binary in [('reference',ref)]+([('candidate',args.candidate.resolve())] if args.candidate else []):
  if folder.exists():shutil.rmtree(folder)
  folder.mkdir()
  for name,text in case['files'].items():f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(text)
  for name in case['dirs']:(folder/name).mkdir(parents=True,exist_ok=True)
  for name,target in case['links'].items():f=folder/name;f.parent.mkdir(parents=True,exist_ok=True);f.symlink_to(target)
  for name,target in case['hardlinks'].items():os.link(folder/target,folder/name)
  for name,mode in case['modes'].items():(folder/name).chmod(mode)
  before=snapshot(folder);times={str(f.relative_to(folder)):f.stat().st_mtime_ns for f in folder.rglob('*') if f.is_file() and not f.is_symlink()};r=subprocess.run([str(binary),'fmt',*case['argv']],input=case['stdin'].encode('utf-8'),cwd=folder,env={**E,**case['env']},capture_output=True,timeout=20);after=snapshot(folder);unchanged={name:(folder/name).stat().st_mtime_ns==t for name,t in times.items() if (folder/name).exists()};pair.append({'compiler':label,'exit':r.returncode,'stdout':r.stdout.decode('utf-8'),'stderr':r.stderr.decode('utf-8'),'before':before,'after':after,'mtime_unchanged':unchanged})
 row={'case':case,'observations':pair}
 if len(pair)==2:row['matches']=all(pair[0][key]==pair[1][key] for key in ['exit','stdout','stderr','after','mtime_unchanged'])
 rows.append(row);output.write_text(json.dumps(rows,indent=2,ensure_ascii=False));print(case['name'],[(x['compiler'],x['exit']) for x in pair],row.get('matches'),flush=True)
print('Cases',len(rows),flush=True)

for row in rows:
 if row['case']['name'].startswith('golden-') and not row['case']['name'].startswith('golden-fixpoint-'):
  name=row['case']['name'][7:];expected=(goldens/(name+'_expected.coil')).read_text()
  for observation in row['observations']:assert observation['stdout']==expected,(name,observation['compiler'])
assert all(row['matches'] for row in rows),[row['case']['name'] for row in rows if not row['matches']]
print(f"{len(rows)} exact formatter CLI comparisons passed")
