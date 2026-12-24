"""Dependency link flags: public ownership, validation, ordering and activation."""
from pathlib import Path
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);options=parser.parse_args();options.output.parent.mkdir(parents=True,exist_ok=True)
import subprocess,tempfile,os,json,shutil
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_NAMESPACE_ROOTS='src:dep:other:dep-extra',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
common=['--dep-name','1:one','--dep-package','1:dep','--dep-name','2:two','--dep-package','2:other']
command=lambda id,label,fail=False:['--dep-native-command',str(id)+':echo '+label+' >> calls; '+('exit 37' if fail else 'echo -lm')]
used='(module app.main) (import "dep.api" :as dep) (defn main [] (-> i64) (dep/answer))';plain='(module app.main) (defn main [] (-> i64) 42)';cases=[]
def add(name,flags,source=used,expected=None,output='program',command='build'):cases.append(dict(name=name,flags=flags,source=source,expected=expected,output=output,command=command))
add('selected-provider',common+command(1,'one'),expected=(0,42,'one\n'))
add('unselected-provider',common+command(1,'one'),source=plain,expected=(0,42,''))
add('imported-unused-function',common+command(1,'one'),source='(module app.main) (import "dep.api" :as dep) (defn main [] (-> i64) 42)',expected=(0,42,'one\n'))
add('metaprogram-use-module',common+command(1,'one')+['--use','dep.api'],source=plain)
add('requires-closure',common+command(1,'one')+command(2,'two')+['--dep-requires','1:2'],expected=(0,42,'one\ntwo\n'))
add('entry-order-across-packages',common+command(1,'A')+command(2,'B')+command(1,'C')+['--dep-requires','1:2'],expected=(0,42,'A\nB\nC\n'))
add('unselected-failing-provider',common+command(2,'two',True),expected=(0,42,''))
add('selected-failing-provider',common+command(1,'one',True),expected=(1,None,'one\n'))
add('semantic-output-skips-provider',common+command(1,'one'),expected=(0,None,''),output='/dev/null')
add('explicit-check-skips-provider',common+command(1,'one'),expected=(0,None,''),command='check')
add('semantic-failure-skips-provider',common+command(1,'one'),source='(module app.main) (import "dep.api" :as dep) (defn main [] (-> i64) "bad")',expected=(1,None,''))
add('selected-literal-link-failure',common+['--dep-link','1:-lcoil_missing_selected_dependency'],expected=(1,None,''))
add('unselected-literal-link-failure',common+['--dep-link','2:-lcoil_missing_selected_dependency'],expected=(0,42,''))
add('root-segment-boundary',['--dep-name','1:one','--dep-package','1:dep']+command(1,'one',True),source='(module app.main) (import "other.api" :as dep) (defn main [] (-> i64) (dep/answer))',expected=(0,42,''))
add('overlapping-roots',['--dep-name','1:one','--dep-package','1:.','--dep-name','2:two','--dep-package','2:dep']+command(1,'one')+command(2,'two'))
for flag,value in [('--dep-name','bad'),('--dep-name','0:zero'),('--dep-name','-1:negative'),('--dep-name',':empty'),('--dep-name','abc:name'),('--dep-requires','1:invalid')]:add('malformed-'+flag[2:]+'-'+value,[flag,value],source=plain,expected=(1,None,''))
for value in ['1:0','1:-2','1:999']:
 add('requires-payload-'+value,common+command(1,'one')+['--dep-requires',value])
add('empty-provider',common+['--dep-native-command','1:'])
add('missing-package-root',['--dep-name','1:one','--dep-package','1:missing']+command(1,'one',True))
add('relative-root-preserved',common+command(1,'one'),expected=(0,42,''))
add('entry-root-membership',['--dep-name','1:one','--dep-package','1:src']+command(1,'one'),source=plain)
add('check-ignores-malformed-dependency-tag',['--dep-name','bad'],source=plain,expected=(0,None,''),command='check')
add('semantic-build-validates-name-tag',['--dep-name','bad'],source=plain,expected=(1,None,''),output='/dev/null')
add('run-validates-name-tag',['--dep-name','bad'],source=plain,expected=(1,None,''),command='run')
add('semantic-build-validates-requires-tag',['--dep-requires','1:invalid'],source=plain,expected=(1,None,''),output='/dev/null')
add('selected-pkg-provider',common+['--dep-native-pkg','1:example'],expected=(0,42,''))
add('empty-pkg-provider',common+['--dep-native-pkg','1:'],expected=(1,None,''))
add('unselected-empty-pkg-provider',common+['--dep-native-pkg','2:'],expected=(0,42,''))
add('semantic-empty-pkg-provider',common+['--dep-native-pkg','1:'],expected=(0,None,''),output='/dev/null')
expected_pkg={'selected-pkg-provider':'--libs-only-l:example\n--libs-only-L:example\n',
              'empty-pkg-provider':'--libs-only-l:\n'}
add('entry-self-use',['--dep-name','1:entry','--dep-package','1:src']+command(1,'one')+['--use','app.main'],source=plain,expected=(0,42,''))
add('entry-self-import',['--dep-name','1:entry','--dep-package','1:src']+command(1,'one'),source='(module app.main) (import "app.main" :as self) (defn main [] (-> i64) 42)',expected=(0,42,''))
additional={
 'metaprogram-use-module':(0,42,'one\n'), 'overlapping-roots':(0,42,'one\ntwo\n'),
 'requires-payload-1:0':(0,42,'one\n'), 'requires-payload-1:-2':(0,42,'one\n'),
 'requires-payload-1:999':(0,42,'one\n'), 'empty-provider':(0,42,''),
 'missing-package-root':(0,42,''), 'entry-root-membership':(0,42,'')}
for case in cases:
 if case['expected'] is None:case['expected']=additional[case['name']]
rows=[]
with tempfile.TemporaryDirectory(prefix='dep-protocol-',dir=options.output.parent.resolve()) as temp:
 for case in cases:
  folder=Path(temp)/str(len(rows));pair=[]
  for label,path in [('reference',options.reference),('candidate',options.candidate)]:
   if folder.exists():shutil.rmtree(folder)
   for d in ['src','dep','other','dep-extra']:(folder/d).mkdir(parents=True)
   for f,t in [('src/main.coil',case['source']),('dep/lib.coil','(module dep.api) (export answer) (defn answer [] (-> i64) 42)'),('other/lib.coil','(module unused.api) (export answer) (defn answer [] (-> i64) 42)'),('dep-extra/lib.coil','(module other.api) (export answer) (defn answer [] (-> i64) 42)')]: (folder/f).write_text(t)
   args=[case['command'],'src/main.coil',*case['flags']]+(['-o',case['output'],'--quiet'] if case['command']=='build' else [])
   if case['name']!='relative-root-preserved':
    for i in range(len(args)-1):
     if args[i]=='--dep-package':
      id,root=args[i+1].split(':',1);args[i+1]=id+':'+str((folder/root).resolve())
   env=E
   if '--dep-native-pkg' in case['flags']:
    (folder/'bin').mkdir();pkg=folder/'bin/pkg-config';pkg.write_text('#!/bin/sh\ncase "$1" in --libs-only-L) package="$3";; *) package="$2";; esac\nprintf "%s:%s\\n" "$1" "$package" >> pkg-calls\nif test -z "$package"; then exit 37; fi\ncase "$1" in --libs-only-l) echo -lm;; --libs-only-L) true;; *) exit 1;; esac\n');pkg.chmod(0o755);env={**E,'PATH':str(folder/'bin')+':'+E['PATH']}
   r=subprocess.run([str(Path(path).resolve()),*args],cwd=folder,env=env,capture_output=True,timeout=120);run=subprocess.run([str(folder/'program')],cwd=folder,env=E,capture_output=True,timeout=10).returncode if r.returncode==0 and (folder/'program').exists() else None;value=dict(compiler=label,exit=r.returncode,run=run,calls=(folder/'calls').read_text() if (folder/'calls').exists() else '',stdout=r.stdout.decode(),stderr=r.stderr.decode(),pkg_calls=(folder/'pkg-calls').read_text() if (folder/'pkg-calls').exists() else '');pair.append(value)
  row=dict(case=case,observations=pair,known_reference_contract=(tuple(pair[0][k] for k in ['exit','run','calls'])==tuple(case['expected'])) if case['expected'] is not None else None,outcome_match=all(pair[0][k]==pair[1][k] for k in ['exit','run','calls','pkg_calls']) and all(v['pkg_calls']==expected_pkg.get(case['name'],'') for v in pair));rows.append(row);options.output.write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],[(v['exit'],v['run'],v['calls'].splitlines()) for v in pair],flush=True)
assert all(r['known_reference_contract'] is not False for r in rows),'reference contract differs from independent expectation'
print('reference cases',len(rows),'candidate matches',sum(r['outcome_match'] for r in rows),flush=True)
assert all(r['outcome_match'] for r in rows), 'dependency link protocol remains incomplete'
