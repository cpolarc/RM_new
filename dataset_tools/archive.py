"""Seal a self-contained archive, read all entries back, then atomically publish it."""
from pathlib import Path
import hashlib,os,sys,subprocess
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
def sha(b):return hashlib.sha256(b).hexdigest()
def seal(root,dest):
    if dest.exists():raise FileExistsError(dest)
    files=[p for p in sorted(root.rglob('*')) if p.is_file() and not p.name.startswith('.') and p.name!='SHA256SUMS']
    sizes=0;checks=[]
    with ZipFile(dest,'x',allowZip64=True) as z:
        for i,p in enumerate(files,1):
            if p.is_symlink():raise ValueError(p)
            data=p.read_bytes();sizes+=len(data)
            rel=p.relative_to(root).as_posix()
            checks.append(f'{sha(data)}  {rel}\n')
            z.writestr(root.name+'/'+rel,data,compress_type=ZIP_STORED if p.suffix.lower()=='.jpg' else ZIP_DEFLATED)
            if i%5000==0:print('packed',i,sizes,flush=True)
        (root/'SHA256SUMS').write_text(''.join(checks))
        z.write(root/'SHA256SUMS',root.name+'/SHA256SUMS',compress_type=ZIP_DEFLATED)
def check(root,dest):
    with ZipFile(dest,'r') as z:
        data=z.read(root.name+'/SHA256SUMS')
        if data!=(root/'SHA256SUMS').read_bytes():raise ValueError('file list mismatch')
        sums={p:s for s,p in (r.split('  ',1) for r in data.decode().splitlines())}
        if len(z.infolist())!=len(sums)+1:raise ValueError('wrong member count')
        for j,(p,h) in enumerate(sums.items(),1):
            msg=z.read(root.name+'/'+p)
            if sha(msg)!=h or msg!=(root/p).read_bytes():raise ValueError(p)
            if j%5000==0:print('read back',j,flush=True)
        return len(sums)
if __name__=='__main__':
    root=Path('outputs/RM2027_Armor10K')
    stage=root.with_suffix('.zip.partial');dest=Path.home()/'Desktop/RM2027_Armor10K.zip'
    if dest.exists():raise FileExistsError(dest)
    seal(root,stage)
    n=check(root,stage)
    subprocess.run([sys.executable,str(root/'verify_pack.py')],check=True)
    with stage.open('rb') as f:hexid=hashlib.file_digest(f,'sha256').hexdigest()
    (Path('outputs')/'RM2027_Armor10K.zip.sha256').write_text(f'{hexid}  {dest.name}\n')
    if dest.exists():raise FileExistsError(dest)
    os.rename(stage,dest)
    print('Published',dest,n+1,dest.stat().st_size,hexid,flush=True)
