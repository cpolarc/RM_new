"""Sample on the presentation timeline, preserving the whole 16:9 field of view."""
import csv, re, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT=Path.home()/'Downloads/新装甲板视频素材-无声音'
NAMES=[f'{color}_{n}' for color in ('red','blue') for n in '1347']
VAL=set('2r1_1 3r3_2 5r4_1 3r7_3 5b1_1 2b3_1 3b4_2 5b7_2'.split())
TEST=set('3r1_3 5r3_1 2r4_1 5r7_2 2b1_1 3b3_2 5b4_1 3b7_4'.split())

def identify(p):
    cam,color,num,f=p.parts[-4:]
    distance=re.search(r'距离≈(\d)m',cam)[1]
    team={'红方':'r','蓝方':'b'}[color]
    return f'{distance}{team}{num[0]}_{p.stem}', '1347'.index(num[0])+4*(team=='b')

def inventory(root=ROOT):
    rows=[]
    for p in sorted(root.rglob('*.mp4')):
        vid,cls=identify(p)
        rows.append(dict(id=vid,cls=cls,name=NAMES[cls],split='val' if vid in VAL else 'test' if vid in TEST else 'train',source=str(p.relative_to(root))))
    return rows

def sample(r):
    vid=r['id']
    out=Path('tmp/frames')/vid
    done=out/'done'
    if done.exists(): return
    out.mkdir(parents=True,exist_ok=True)
    t=time.time()
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-y']
    if sys.platform=='darwin': cmd+=['-hwaccel','videotoolbox']
    subprocess.run(cmd+['-i',str(ROOT/r['source']),'-vf','fps=4,scale=1920:1080:flags=area','-pix_fmt','yuvj444p','-q:v','2','-threads','3','-start_number','0',str(out/'%04d.jpg')],check=True)
    n=len(list(out.glob('*.jpg')))
    if not n: raise RuntimeError(vid)
    done.write_text(str(n))
    print(vid,n,round(time.time()-t,2),flush=True)

if __name__=='__main__':
    rows=inventory()
    with open('outputs/sources.csv','w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(sample,sorted(rows,key=lambda r:(r['id'][-1],r['id'][2],r['id'][0],r['id'][1]))))
