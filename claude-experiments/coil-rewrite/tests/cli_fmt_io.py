from pathlib import Path
import argparse, subprocess, json, os, sys, hashlib
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='')
rows=[]
nonblocking=r'''
import fcntl,os,subprocess,sys,time,json,hashlib
src=b"(defn f [] (-> i64)\n  1)\n\n"*6000
ir,iw=os.pipe();orr,ow=os.pipe()
for fd in (ir,ow):fcntl.fcntl(fd,fcntl.F_SETFL,fcntl.fcntl(fd,fcntl.F_GETFL)|os.O_NONBLOCK)
p=subprocess.Popen([sys.argv[1],"fmt","-"],stdin=ir,stdout=ow,stderr=subprocess.PIPE)
os.close(ir);os.close(ow);time.sleep(.1)
v=memoryview(src)
while v:
 n=os.write(iw,v[:16384]);v=v[n:];time.sleep(.005)
os.close(iw);time.sleep(.2)
out=bytearray()
while True:
 chunk=os.read(orr,65536)
 if not chunk:break
 out.extend(chunk)
os.close(orr);error=p.stderr.read();rc=p.wait()
print(json.dumps({'exit':rc,'input_bytes':len(src),'output_bytes':len(out),'output_sha256':hashlib.sha256(out).hexdigest(),'expected':out==src[:-1],'stderr':error.decode()}))
'''
for case in ['nonblocking-pipes','closed-stdin','closed-stdout']:
 pair=[]
 for name,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
  if case=='nonblocking-pipes':
   r=subprocess.run([sys.executable,'-c',nonblocking,str(binary)],capture_output=True,text=True,env=E,timeout=30)
   assert r.returncode==0,(case,name,r.stdout,r.stderr)
   observation=json.loads(r.stdout);assert observation['expected'] and observation['exit']==0
  else:
   fd=0 if case=='closed-stdin' else 1
   r=subprocess.run([str(binary),'fmt','-'],input=b'(defn f [] (-> i64) 1)',capture_output=True,env=E,preexec_fn=lambda:os.close(fd),timeout=20)
   observation={'exit':r.returncode,'stdout':r.stdout.decode(),'stderr':r.stderr.decode()}
   assert r.returncode==1,(case,name,observation)
  pair.append({'compiler':name,**observation})
 row={'case':case,'observations':pair,'matches':{k:v for k,v in pair[0].items() if k!='compiler'}=={k:v for k,v in pair[1].items() if k!='compiler'}}
 rows.append(row);args.output.write_text(json.dumps(rows,indent=2));print(case,row['matches'],flush=True)
assert all(r['matches'] for r in rows)

# Wall times and allocation measurements must describe each compiler's actual
# work. Verify the reporting protocol without pretending these values are equal.
import re
for case,argv,env,expected_exit in [
    ('timings-help',['--timings','--help'],{},0),
    ('timings-unknown',['--timings','--wat'],{},2),
    ('trace-help',['--help'],{'COIL_TRACE':'1'},0),
    ('trace-disabled',['--help'],{'COIL_TRACE':'0'},0),
]:
    pair=[]
    for name,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
        r=subprocess.run([str(binary),'fmt',*argv],capture_output=True,text=True,env={**E,**env},timeout=20)
        assert r.returncode==expected_exit,(case,name,r.stderr)
        if case.startswith('timings-'):
            assert re.search(r'coil timings \(inclusive; wall \d+ms; threaded spans can exceed wall\)',r.stderr),(case,name,r.stderr)
            assert '      ms     %  calls  phase\n' in r.stderr
            assert ('driver.manifest' in r.stderr or '1 spans under 1 ms not shown' in r.stderr)
        elif case=='trace-help':
            assert 'coil-trace begin driver.manifest\n' in r.stderr
            assert re.search(r'coil-trace end driver.manifest \d+ms\n',r.stderr)
            metrics={key:int(value) for key,value in re.findall(r'coil-profile\tarena\.(live|peak|capacity)\tdriver.manifest\t(\d+)',r.stderr)}
            assert 0<metrics['live']<=metrics['peak']<=metrics['capacity'],(name,metrics)
        else:
            assert r.stderr==''
        pair.append({'compiler':name,'exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    assert pair[0]['stdout']==pair[1]['stdout'],case
    rows.append({'case':case,'observations':pair,'protocol_passed':True,'comparison':'Actual timing/allocation values are compiler-specific; output protocol and exits verified.'})
    args.output.write_text(json.dumps(rows,indent=2));print(case,'protocol passed',flush=True)
