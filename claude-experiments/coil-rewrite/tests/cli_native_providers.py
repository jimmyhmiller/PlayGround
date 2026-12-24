from pathlib import Path
import os,json,subprocess,tempfile,stat,argparse
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
ref=args.reference.resolve();candidate=args.candidate.resolve()
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
base='[package]\nname="app"\nentry="src/main.coil"\n[native-dependencies]\n'
cases=[]
def add(name,cmd,provider,source='(module app.main) (defn main [] (-> i64) 42)',argv=None):cases.append(dict(name=name,cmd=cmd,provider=provider,source=source,argv=argv or []))
for cmd in ['build','run','check']:
 add(cmd+'-command',cmd,"echo visit >> calls; echo -lm")
 add(cmd+'-command-failure',cmd,"echo visit >> calls; exit 7")
 add(cmd+'-command-body-error',cmd,"echo visit >> calls; echo -lm",'(module app.main) (defn main [] (-> i64) "bad")')
 add(cmd+'-pkg',cmd,{'pkg-config':'example package'})
add('build-command-empty','build','echo visit >> calls; true')
add('build-command-late-failure','build','echo visit >> calls; if test -e first; then exit 9; else touch first; fi; echo -lm')
add('build-pkg-injection-literal','build',{'pkg-config':'example; touch INJECTED'})
add('build-command-link-failure','build','echo visit >> calls; echo -lcoil_missing_native_provider_library')
for cmd in ['build','run','check']:
 add(cmd+'-explicit-command',cmd,"echo visit >> calls; echo -lm",argv=['src/main.coil'])
 add(cmd+'-explicit-failure',cmd,"echo visit >> calls; exit 7",argv=['src/main.coil'])
add('check-library-command','check','echo visit >> calls; echo -lm','(module app.lib) (defn answer [] (-> i64) 42)')
cases[-1].update(manifest='[package]\nname="app"\n[native-dependencies]\n',source_path='src/lib.coil')
add('check-empty-library-command','check','echo visit >> calls; echo -lm')
cases[-1].update(manifest='[package]\nname="app"\n[native-dependencies]\n',source_path=None)
add('build-missing-manifest-entry','build','echo visit >> calls; exit 7')
cases[-1].update(manifest='[package]\nname="app"\nentry="src/missing.coil"\n[native-dependencies]\n')
add('build-pkg-link-flags-used','build',{'pkg-config':'force-missing'})
add('build-provider-multiple-lines','build','echo visit >> calls; echo -lm; echo -lSystem')
add('reject-pkg-apostrophe','build',{'pkg-config':"example'package"})
add('build-provider-quoted-temp','build','echo visit >> calls; echo -lm')
cases[-1]['quoted_temp']=True
for command in ['build','run','check']:
 add(command+'-inherited-project-command',command,'echo visit >> calls; echo -lm')
 cases[-1]['env']={'COIL_NAMESPACE_ROOTS':'src'}
for command in ['build','run','check']:
 add(command+'-inherited-provider-parent-environment',command,'echo ${COIL_PACKAGE_NAME-unset} >> calls; echo -lm')
 cases[-1]['env']={'COIL_NAMESPACE_ROOTS':'src','COIL_PACKAGE_NAME':'parent'}
add('check-inherited-library-command','check','echo visit >> calls; echo -lm','(module app.lib) (defn answer [] (-> i64) 42)')
cases[-1].update(manifest='[package]\nname="app"\n[native-dependencies]\n',source_path='src/lib.coil',env={'COIL_NAMESPACE_ROOTS':'src'})
add('check-inherited-empty-library-command','check','echo visit >> calls; echo -lm')
cases[-1].update(manifest='[package]\nname="app"\n[native-dependencies]\n',source_path=None,env={'COIL_NAMESPACE_ROOTS':'src'})
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-native-provider-',dir=args.output.parent.resolve()) as folder:
 folder=Path(folder)
 for case in cases:
  d=folder/case['name'];pair=[]
  for label,binary in [('reference',ref),('rewrite',candidate)]:
   import shutil
   if d.exists():shutil.rmtree(d)
   (d/'src').mkdir(parents=True);(d/'bin').mkdir()
   provider=case['provider'] if isinstance(case['provider'],dict) else {'flags-command':case['provider']}
   # Simple quoted values, no embedded double quotes in this corpus.
   value=', '.join(k+'='+json.dumps(v) for k,v in provider.items())
   (d/'Coil.toml').write_text(case.get('manifest',base)+'native = { '+value+' }\n')
   if case.get('source_path','src/main.coil') is not None:(d/case.get('source_path','src/main.coil')).write_text(case['source'])
   script=d/'bin/pkg-config';script.write_text('#!/bin/sh\nprintf "%s\\n" "$#:$*" >> pkg-calls\ncase "$1" in\n--exists) exit 0;;\n--libs-only-l) if test "$2" = force-missing; then echo -lcoil_missing_pkg_provider_library; else echo -lm; fi;;\n--libs-only-L) echo -Wl,-rpath,/tmp/coil-native-provider;;\nesac\n');script.chmod(0o755)
   env={**E,'PATH':str(d/'bin')+':/opt/homebrew/opt/llvm/bin:'+E.get('PATH','')}
   env.update(case.get('env',{}))
   if case.get('quoted_temp'):
    path=d/"tmp ' ; $literal";path.mkdir();env['TMPDIR']=str(path)+'/'
   r=subprocess.run([str(binary),case['cmd'],*case['argv']],cwd=d,env=env,capture_output=True,timeout=60)
   binaries=[p for p in d.rglob('*') if p.is_file() and p.read_bytes()[:4]==b'\xcf\xfa\xed\xfe'];runs=[]
   for p in binaries:
    v=subprocess.run([str(p)],cwd=d,env=env,capture_output=True,timeout=15);runs.append(dict(path=str(p.relative_to(d)),exit=v.returncode,stdout=v.stdout.decode(),stderr=v.stderr.decode()))
   pair.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),calls=(d/'calls').read_text() if (d/'calls').exists() else '',pkg_calls=(d/'pkg-calls').read_text() if (d/'pkg-calls').exists() else '',injected=(d/'INJECTED').exists(),binaries=runs))
  norm=[{k:v for k,v in p.items() if k not in ['compiler','stderr']} for p in pair];row=dict(case=case,observations=pair,outcome_match=norm[0]==norm[1],exact_match=norm[0]==norm[1] and pair[0]['stderr']==pair[1]['stderr']);rows.append(row);args.output.write_text(json.dumps(rows,indent=2));print(case['name'],row['outcome_match'],[(v['exit'],v['calls'].count('visit'),v['pkg_calls'].splitlines()) for v in pair],flush=True)
print(len(rows),'cases;',sum(r['outcome_match'] for r in rows),'outcome;',sum(r['exact_match'] for r in rows),'exact')

# Original ignores a late provider failure; keep both observations visible.
assert {r['case']['name'] for r in rows if not r['outcome_match']} == {'build-command-late-failure'}
