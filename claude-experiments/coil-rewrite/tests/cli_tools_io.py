"""Compare tool I/O and logging with the pinned original.

Logging checks append real tool invocations to the existing balance log. They do
not replace HOME or rewrite existing records. Two known upstream bugs are kept
as reference behavior: clean output errors and missing refusal log entries.
"""
from pathlib import Path
import argparse,json,os,subprocess,tempfile,time,sys
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
E={k:v for k,v in os.environ.items() if not k.startswith('COIL_')};E.update(COIL_META_CACHE='0',COIL_CT_UNITS='0',COIL_UNITS='',COIL_BALANCE_LOG='0')
rows=[]
with tempfile.TemporaryDirectory(prefix='coil-tools-io-',dir=args.output.parent.resolve()) as root:
 root=Path(root);clean=root/'clean.coil';broken=root/'broken.coil';refused=root/'refused.coil'
 clean.write_text('(defn f [] 42)\n');broken.write_text('(defn f [] 42\n');refused.write_text('(a [b))\n')
 for case,argv,fd,expected in [
  ('balance-clean-stdout',['balance',str(clean)],1,0),
  ('balance-repaired-stdout',['balance',str(broken)],1,1),
  ('edit-show-stdout',['edit',str(clean),'--form','defn f','--show'],1,1),
  ('edit-replace-stdin',['edit',str(clean),'--form','defn f'],0,1),
 ]:
  pair=[]
  for label,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
   r=subprocess.run([str(binary),*argv],input=b'(defn f [] 43)',capture_output=True,env=E,preexec_fn=lambda:os.close(fd),timeout=20)
   assert r.returncode==expected,(case,label,r.returncode,r.stderr)
   pair.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode()))
  row=dict(case=case,observations=pair,matches=all(pair[0][k]==pair[1][k] for k in ['exit','stdout','stderr']));rows.append(row);assert row['matches'];print(case,'matched',flush=True)

 # Observe real logging without replacing HOME or changing existing log records.
 # Absolute tool-owned paths distinguish these invocations from concurrent tools.
 log=Path.home()/'.coil'/'balance-log.jsonl'
 for case,path,flags,outcome,cause,guessed,enabled in [
  ('clean-log',clean,[],'clean','',0,True),
  ('repair-log',broken,[],'repaired','plausible',1,True),
  ('check-no-log',broken,['--check'],None,None,0,True),
  ('refusal-no-log',refused,[],None,None,0,True),
  ('logging-disabled',clean,[],None,None,0,False),
 ]:
  pair=[]
  for label,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
   offset=log.stat().st_size if log.exists() else 0;start=int(time.time())
   r=subprocess.run([str(binary),'balance',*flags,str(path)],capture_output=True,env={**E,'COIL_BALANCE_LOG':'1' if enabled else '0'},timeout=20);end=int(time.time())
   data=log.read_bytes()[offset:] if log.exists() else b''
   records=[json.loads(line) for line in data.splitlines() if line]
   records=[rec for rec in records if rec.get('path')==str(path)]
   if outcome is None:assert records==[],(case,label,records)
   else:
    assert len(records)==1,(case,label,records)
    rec=records[0];assert start-1<=rec['t']<=end+1,(case,label,rec)
    assert {k:v for k,v in rec.items() if k!='t'}==dict(cmd='balance',path=str(path),outcome=outcome,cause=cause,tried=0,matches=0,guessed=guessed,capped=False),(case,label,rec)
   pair.append(dict(compiler=label,exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),records=records))
  # The timestamps are real wall time, so validate them above and compare all
  # remaining fields and output literally.
  normalized=[{**v,'records':[{k:value for k,value in rec.items() if k!='t'} for rec in v['records']]} for v in pair]
  assert all(normalized[0][k]==normalized[1][k] for k in ['exit','stdout','stderr','records'])
  rows.append(dict(case=case,observations=pair,protocol_passed=True,comparison='All fields except independently validated wall-clock timestamps compared exactly.'));print(case,'matched',flush=True)

 # The same stream helpers used by fmt must also read a whole replacement and
 # write the whole splice through nonblocking pipes.
 script=r'''
import os,sys,subprocess,fcntl,time,json,hashlib
src=b"(defn replacement [] (-> i64)\n  1)\n\n"*6000
ir,iw=os.pipe();orr,ow=os.pipe()
for fd in (ir,ow):fcntl.fcntl(fd,fcntl.F_SETFL,fcntl.fcntl(fd,fcntl.F_GETFL)|os.O_NONBLOCK)
p=subprocess.Popen([sys.argv[1],'edit',sys.argv[2],'--form','defn f'],stdin=ir,stdout=ow,stderr=subprocess.PIPE)
os.close(ir);os.close(ow);time.sleep(.1);v=memoryview(src)
while v:
 n=os.write(iw,v[:16384]);v=v[n:];time.sleep(.005)
os.close(iw);time.sleep(.2);out=bytearray()
while True:
 part=os.read(orr,65536)
 if not part:break
 out.extend(part)
os.close(orr);error=p.stderr.read();rc=p.wait()
assert rc==0 and error==b'' and out.count(b'(defn replacement')==6000,(rc,error,len(out))
print(json.dumps(dict(exit=rc,bytes=len(out),sha256=hashlib.sha256(out).hexdigest(),stderr=error.decode())))
'''
 pair=[]
 for label,binary in [('reference',args.reference.resolve()),('candidate',args.candidate.resolve())]:
  r=subprocess.run([sys.executable,'-c',script,str(binary),str(clean)],capture_output=True,text=True,env=E,timeout=30)
  assert r.returncode==0,(label,r.stdout,r.stderr);pair.append(dict(compiler=label,**json.loads(r.stdout)))
 assert {k:v for k,v in pair[0].items() if k!='compiler'}=={k:v for k,v in pair[1].items() if k!='compiler'}
 rows.append(dict(case='edit-nonblocking-pipes',observations=pair,matches=True));print('edit-nonblocking-pipes matched',flush=True)
args.output.write_text(json.dumps(rows,indent=2))
