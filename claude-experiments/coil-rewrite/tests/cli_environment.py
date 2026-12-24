"""Compare the process environment observed by native Code macros; no timing claims."""
from pathlib import Path
import argparse,json,os,subprocess,tempfile,shutil
p=argparse.ArgumentParser();p.add_argument("--reference",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
base=Path.cwd();out=args.output.resolve().parent;out.mkdir(parents=True,exist_ok=True)
keys=['COIL_NAMESPACE_ROOTS','COIL_NAMESPACE_EXCLUDES','COIL_READERS','COIL_MODULE_MAP','COIL_MANIFEST_PROVIDERS','COIL_MANIFEST_PATH','COIL_PACKAGE_NAME','COIL_STDLIB','COIL_STDLIB_PROFILE','COIL_PRELUDE','COIL_CORE_PROVIDERS','COIL_DEP_dep','COIL_WORKSPACE_PACKAGES']
source='(module app) (extern getenv [(ptr i8)] (-> (ptr i8))) (extern puts [(ptr i8)] (-> i32)) (defn stamp [] (-> Code) '+''.join('(puts c"'+k+'") (let [v (getenv c"'+k+'")] (if (= (cast u64 v) 0) (puts c"<absent>") (puts v))) ' for k in keys)+'(quote 42)) (defn main [] (-> i64) (stamp))'
manifest='[package]\nname="app"\nentry="a.coil"\n'
cases=[('root',{'Coil.toml':manifest,'a.coil':source},{},'.'),('standalone',{'a.coil':source},{},'.'),('inherited-empty',{'Coil.toml':manifest,'a.coil':source},{'COIL_NAMESPACE_ROOTS':''},'.'),('inherited-language',{'Coil.toml':manifest,'a.coil':source},{'COIL_NAMESPACE_ROOTS':'','COIL_STDLIB':'1','COIL_PRELUDE':''},'.'),('path-dependency',{'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n','a.coil':source,'dep/lib.coil':'(module dep) (defn value [] (-> i64) 1)'},{},'.'),('workspace-member',{'Coil.toml':'[workspace]\nname="ws"\nmembers=["app"]\n','app/Coil.toml':manifest,'app/a.coil':source.replace('(module app)', '(module ws.app.main)')},{},'app')]
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
cases.append(('configured-mappings',{'Coil.toml':manifest+'[modules]\n"app.other"="other.coil"\n','a.coil':source,'other.coil':'(module app.other) (defn value [] (-> i64) 1)'},{},'.'))
cases.append(('transitive-dependency',{'Coil.toml':manifest+'[dependencies]\ndep={path="dep"}\n','a.coil':source,'dep/Coil.toml':'[package]\nname="dep"\n[dependencies]\nleaf={path="../leaf"}\n','dep/lib.coil':'(module dep.lib) (defn value [] (-> i64) 1)','leaf/lib.coil':'(module leaf.lib) (defn value [] (-> i64) 1)'},{},'.'))
cases.append(('unused-guest-reader',{'Coil.toml':manifest+'[readers]\n".guest"="app.reader"\n','a.coil':source,'reader.coil':'(module app.reader) (reader-provider "app.reader" read-source) (defn read-source [(context Code)] (-> Code) (quote 42))','unused.guest':'// coil-module: app.guest\nintentionally opaque guest syntax { [ )'},{},'.'))
cases=[(*case,['build','a.coil','-o','program','--quiet']) for case in cases]
parent={'COIL_NAMESPACE_ROOTS':'','COIL_PACKAGE_NAME':'parent','COIL_MODULE_MAP':'app.other=outside.coil\n'}
for name,argv in [('explicit-file-preserves-parent-metadata',['build','a.coil','-o','program','--quiet']),('implicit-project-publishes-local-metadata',['build','-o','program','--quiet'])]:
 cases.append((name,{'Coil.toml':manifest,'a.coil':source,'outside.coil':'(module app.other)'},parent,'.',argv))
rows=[]
with tempfile.TemporaryDirectory(dir=out) as tmp:
 for name,files,extra,cwd,argv in cases:
  folder=Path(tmp)/name;folder.mkdir()
  for f,t in files.items():p=folder/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(t)
  observations=[]
  for label,compiler in [('reference',args.reference),('candidate',args.candidate)]:
   r=subprocess.run([str(compiler.resolve()),*argv],cwd=folder/cwd,env={**E,**extra},capture_output=True,timeout=120)
   observations.append({'compiler':label,'exit':r.returncode,'stdout':r.stdout.decode(),'stderr':r.stderr.decode()})
  a,b=observations;row={'name':name,'files':files,'env':extra,'cwd':cwd,'argv':argv,'observations':observations,'exact':all(a[k]==b[k] for k in ['exit','stdout','stderr'])};rows.append(row);print(name,row['exact'],a['exit'],b['exit'],flush=True)
  args.output.write_text(json.dumps(rows,indent=2))

assert all(r['exact'] for r in rows), 'environment contract mismatch; see raw observations'
