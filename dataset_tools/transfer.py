"""Small independent streams, with a SHA-256 check on each range and the archive."""
import hashlib,time,subprocess,sys,re
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

def parts(p,size):
    with p.open('rb') as f:
        j=0
        while data:=f.read(size):
            yield j,j*size,len(data),hashlib.sha256(data).hexdigest()
            j+=1
def read_slice(p,x):
    with p.open('rb') as f:
        f.seek(x[1]);data=f.read(x[2])
    if hashlib.sha256(data).hexdigest()!=x[3]:raise ValueError('source changed')
    return data
def extraction(name,folder):
    if not re.fullmatch('[A-Za-z0-9_]+[.]zip',name) or not re.fullmatch('[A-Za-z0-9_]+',folder):
        raise ValueError('transfer path')
    return ('if test -x .trainvenv/bin/python; then py=.trainvenv/bin/python; else py=$(command -v python3); fi; '
            f'test ! -d RM2027_Armor10K && "$py" -m zipfile -e {name} {folder}/extracted && '
            f'"$py" {folder}/extracted/RM2027_Armor10K/verify_pack.py && mv {folder}/extracted/RM2027_Armor10K ./')
def send(p,remote,ssh,workers):
    start=time.monotonic()
    if not re.fullmatch('/[a-zA-Z0-9_/-]+',remote):raise ValueError('remote dir')
    name=p.name
    assert name=='RM2027_Armor10K.zip'
    expected=Path('outputs/RM2027_Armor10K.zip.sha256').read_text().split()[0]
    assert re.fullmatch('[a-f0-9]{64}',expected)
    folder='transfer_'+expected[:12]
    def cmd(command,blob=b'',timeout=400,tries=6):
        for i in range(tries):
            try:
                r=subprocess.run([*ssh,f'set -e; cd {remote}; '+command],input=blob,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
                if not r.returncode:return r.stdout.decode().strip()
                print('SSH attempt',i+1,'exit',r.returncode,flush=True)
                if r.returncode!=255:print(r.stderr.decode()[-250:],flush=True)
            except subprocess.TimeoutExpired:print('stream timeout',i+1,flush=True)
            if i+1<tries:time.sleep(min(30,2**i))
        raise RuntimeError('transfer failed after retries')
    chunks=list(parts(p,32*1024**2))
    known=cmd(f'mkdir -p {folder}; cd {folder}; for f in *.ok; do if test -f "$f"; then sha256sum "$f"; fi; done')
    valid={s[1]:s[0] for line in known.splitlines() if len(s:=line.split())==2}
    todo=[x for x in chunks if valid.get(f'{x[0]:04d}.ok')!=x[3]]
    print('parts',len(chunks),'left',len(todo),'threads',workers,flush=True)
    def one(x):
        j,offset,n,sha=x
        f=f'{j:04d}';t=time.monotonic()
        cmd(f"cd {folder}; cat > {f}.part; echo '{sha}  {f}.part' | sha256sum -c - >/dev/null; mv {f}.part {f}.ok",read_slice(p,x))
        return j,n,round(time.monotonic()-t,2)
    done=0
    with ThreadPoolExecutor(workers) as pool:
        futures=[pool.submit(one,x) for x in todo]
        for i,result in enumerate(as_completed(futures),1):
            j,n,duration=result.result();done+=n;t=time.monotonic()-start
            print('verified',len(chunks)-len(todo)+i,'/',len(chunks),'idx',j,'time',duration,'elapsed',round(t,1),'MB/s',round(done/1e6/t,2),flush=True)
    print(cmd(f"cat {folder}/*.ok >{name}.partial && echo '{expected}  {name}.partial'|sha256sum -c - && mv {name}.partial {name}"),flush=True)
    print(cmd(extraction(name,folder),timeout=650,tries=1),flush=True)
    print('REMOTE_DATA_READY',expected,flush=True)
if __name__=='__main__':
    send(Path.home()/'Desktop/RM2027_Armor10K.zip',sys.argv[2],sys.argv[3:],int(sys.argv[1]))
