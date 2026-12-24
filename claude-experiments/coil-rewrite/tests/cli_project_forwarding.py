"""Public wrapper ownership and forwarding, with independent side-effect contracts."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile,shutil
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);o=p.parse_args();o.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',PATH='/opt/homebrew/opt/llvm/bin:'+E['PATH'])
base='[package]\nname="app"\nsource-roots=["src","tests"]\n';source='(module app.main) (defn main [] (-> i64) 42)';plain='(module app.tests) (deftest answer (assert-eq 42 42))';foreign='(module app.tests) (extern native_answer [] (-> i64)) (deftest answer (assert-eq (native_answer) 42))';cc='long long native_answer(void) { return 42; }\n';provider='[native-dependencies]\nnative={flags-command="echo ${COIL_PACKAGE_NAME-unset} >> calls; echo -lm"}\n';cconfig='[cc]\nsources=["native.c"]\n';meta='(module app.meta) (export answer) (defn answer [] (-> Code) (quote 42))';macrotest='(module app.tests) (deftest macro-answer (assert-eq (answer) 42))'
cases=[]
def add(name,config='',test=plain,args=None,expected=(0,'',0),extra=None,invalid=False,object=False,output=None):cases.append(dict(name=name,config=config,test=test,args=args or ['test','tests/a_test.coil'],expected=expected,env=extra or {},invalid=invalid,object=object,output=output))
add('file-test-root-C',cconfig,foreign,expected=(0,'',1))
add('project-test-root-C',cconfig,foreign,args=['test'],expected=(0,'',1))
add('file-test-root-object','[link]\nobjects=["native.o"]\n',foreign,object=True)
add('file-test-inherited-root-object','[link]\nobjects=["native.o"]\n',foreign,object=True,extra={'COIL_NAMESPACE_ROOTS':'src:tests','COIL_PACKAGE_NAME':'parent'})
add('file-test-root-meta','[metaprograms]\nuse=["app.meta"]\n',macrotest)
add('file-test-profile-meta','[profile.custom]\nuse=["app.meta"]\n',macrotest,args=['test','tests/a_test.coil','--profile','custom'])
add('file-test-manifest-debug','[build]\ndebug=true\n')
add('file-test-invalid-C-provider',cconfig+provider,foreign,expected=(1,'app\n',0),invalid=True)
add('file-test-invalid-filter-C-provider',cconfig+provider,foreign,args=['test','tests/a_test.coil','--filter',''],expected=(2,'app\n',1))
add('file-test-inherited-C-provider',cconfig+provider,foreign,expected=(0,'parent\nparent\n',1),extra={'COIL_NAMESPACE_ROOTS':'src:tests','COIL_PACKAGE_NAME':'parent'})
add('file-build-invalid-C-provider',cconfig+provider,args=['build','src/main.coil','-o','program'],expected=(1,'app\n',0),invalid=True)
add('configured-file-keeps-release-output','[profile.local]\noptimization=0\n',args=['build','src/main.coil','--profile','unrecognized','--quiet'],extra={'COIL_NAMESPACE_ROOTS':'src:tests'},output='build/release/main')
add('configured-file-still-validates-manifest','[profile.local]\nunknown=true\n',args=['build','src/main.coil','-o','program'],extra={'COIL_NAMESPACE_ROOTS':'src:tests'},expected=(1,'',0))
rows=[]
with tempfile.TemporaryDirectory(prefix='project-forwarding-',dir=o.output.parent.resolve()) as temp:
 for case in cases:
  folder=Path(temp)/case['name'];pair=[]
  for label,binary in [('reference',o.reference.resolve()),('candidate',o.candidate.resolve())]:
   if folder.exists():shutil.rmtree(folder)
   (folder/'src').mkdir(parents=True);(folder/'tests').mkdir();(folder/'Coil.toml').write_text(base+case['config']);(folder/'src/main.coil').write_text(source);(folder/'src/meta.coil').write_text(meta);(folder/'tests/a_test.coil').write_text(case['test']);(folder/'native.c').write_text('invalid C { )' if case['invalid'] else cc)
   if case['object']:subprocess.run(['clang','-c','native.c','-o','native.o'],cwd=folder,env=E,capture_output=True,check=True)
   r=subprocess.run([str(binary),*case['args']],cwd=folder,env={**E,**case['env']},capture_output=True,timeout=120);run=None
   if case['output'] and r.returncode==0:run=subprocess.run([str(folder/case['output'])],cwd=folder,capture_output=True,timeout=10).returncode
   value=dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),calls=(folder/'calls').read_text() if (folder/'calls').exists() else '',objects=len(list((folder/'.coil/build/native').rglob('source.o'))),run=run)
   value['conforms']=(value['exit'],value['calls'],value['objects'])==tuple(case['expected']) and (not case['output'] or run==42)
   if case['invalid']:value['conforms']=value['conforms'] and 'native.c:' in value['stderr']
   pair.append(value)
  row=dict(case=case,observations=pair,outcome_match=all(v['conforms'] for v in pair),exact=all(pair[0][k]==pair[1][k] for k in ['exit','stdout','stderr','calls','objects','run']));rows.append(row);o.output.write_text(json.dumps(rows,indent=2)+'\n');print(case['name'],[(v['exit'],v['calls'].splitlines(),v['objects'],v['run'],v['conforms']) for v in pair],flush=True)
assert all(r['observations'][0]['conforms'] for r in rows),'reference contract mismatch'
assert all(r['outcome_match'] for r in rows),'wrapper forwarding remains incomplete; inspect observations'
