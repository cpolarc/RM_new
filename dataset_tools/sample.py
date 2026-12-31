"""Select real observations on disjoint video groups. Preserve the original 4 Hz grid."""
from scripts.sample import inventory, ROOT
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,subprocess,time,os,shutil
OUT=Path('tmp/timeline')
def time_s(k,fps): return (k+.5)/fps
def original_slot(k,fps):
    ratio=fps//4
    return k//ratio if k%ratio==ratio//2 else None
def fps_for(vid):
    if vid.startswith(('3b1','3r4')): return 36
    if vid.startswith(('2b1','2r4','3r3','2r3','3b3','5b1')): return 28
    return 20
def exclude(vid,k,fps):return vid=='3b1_2' and time_s(k,fps)<21.25
def job_list():
    return sorted(inventory(),key=lambda r:(r['id'][4],r['cls'] not in (4,2),r['id'][0]=='5',r['cls'],r['id'][0]))
def extract(row):
    v=row['id']; rate=fps_for(v); folder=OUT/v; folder.mkdir(exist_ok=True,parents=True)
    mark=folder/'done'
    if mark.exists():return
    if shutil.disk_usage(folder).free<5e9:raise RuntimeError('Disk space below 5GB')
    start=time.monotonic()
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-y']
    if sys.platform=='darwin':cmd+=['-hwaccel','videotoolbox']
    subprocess.run(cmd+['-i',str(ROOT/row['source']),'-vf',f'fps={rate},scale=1920:1080:flags=area','-pix_fmt','yuvj444p','-q:v','2','-threads','3','-start_number','0',str(folder/'%05d.jpg')],check=True)
    files=sorted(folder.glob('*.jpg'))
    if not files or int(files[-1].stem)+1!=len(files):raise ValueError(v)
    reuse=0
    for path in files:
        k=int(path.stem)
        if exclude(v,k,rate):path.unlink();continue
        old=original_slot(k,rate)
        if old is None:continue
        prev=Path(f'tmp/frames/{v}/{old:04d}.jpg')
        if prev.exists() and prev.stat().st_size==path.stat().st_size and prev.read_bytes()==path.read_bytes():
            tmp=path.with_suffix('.link')
            if tmp.exists():tmp.unlink()
            os.link(prev,tmp);os.replace(tmp,path);reuse+=1
    mark.write_text(str(len(files)))
    print(v,rate,len(files),reuse,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex: list(ex.map(extract,job_list()))
