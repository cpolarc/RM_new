"""Translate sampled slots into actual 0-based presentation-order indices."""
from pathlib import Path
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import sys, subprocess, json, csv, shutil
from scripts.sample import inventory,NAMES,ROOT
from .sample import fps_for
from zipfile import ZipFile,ZIP_DEFLATED
names=NAMES+['red_base','red_outpost','blue_base','blue_outpost']
folder=Path('tmp/expansion/frameids')
def map_slots(pts,hz,count,base=90000):
    # fps filter rounds near, ties up and emits the last frame assigned to the slot.
    values=[2*val*hz for val in pts]
    return [bisect_left(values,(2*n+1)*base)-1 for n in range(count)]
def obtain(row):
    v=row['id'];p=ROOT/row['source'];out=folder/(v+'.json')
    if out.exists():return
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,time_base,start_pts:packet=pts,flags:format=start_time','-of','json',str(p)]))
    s=d['streams'][0];assert s['time_base']=='1/90000'
    start=round(float(d['format']['start_time'])*90000)
    a=sorted(int(p['pts'])-start for p in d['packets'] if 'D' not in p['flags'])
    assert len(a)==len(set(a))==int(s['nb_frames']), (v,len(a),s)
    out.write_text(json.dumps(dict(pts=a,start=start)))
def check_video(r):
    v=r['id'];n=fps_for(v)
    cmd=['ffmpeg','-v','error','-nostdin','-xerror','-y']
    if sys.platform=='darwin':cmd+=['-hwaccel','videotoolbox']
    cmd+=['-i',str(ROOT/r['source'])]
    for f in (4,n):
        cmd+=['-map','0:v:0','-vf',f'fps={f}','-stats_mux_pre',str(folder/f'{v}_{f}.log'),'-stats_mux_pre_fmt','{n} {ni} {ptsi} {tbi}','-f','null','-']
    subprocess.run(cmd,check=True)
    pts=json.loads((folder/(v+'.json')).read_text())['pts']
    checks=[]
    for f in (4,n):
        lines=(folder/f'{v}_{f}.log').read_text().splitlines()
        ids=map_slots(pts,f,len(lines))
        for j,(k,line) in enumerate(zip(ids,lines)):
            a,b,c,t=line.split()
            if not (j==int(a) and int(b)==k and pts[k]==int(c) and t=='1/90000'):
                raise ValueError((v,j,line,k,pts[k]))
        checks.append(len(ids))
    print(v,*checks,flush=True)
def attach(rows):
    data={r['id']:json.loads((folder/(r['id']+'.json')).read_text()) for r in inventory()}
    by={}
    for r in rows:
        if r.get('kind')=='blender':continue
        name=Path(r['file']).stem
        v=name[:5];s=name[6:];hz=fps_for(v) if s.startswith('t') else 4
        k=int(s.lstrip('t'))
        pts=data[v]['pts']
        if (v,hz) not in by: by[v,hz]=map_slots(pts,hz,int(pts[-1]*hz/90000)+10)
        j=by[v,hz][k]
        assert 0<=j<len(pts)
        r.update(frame_index=j,pts_s=round(pts[j]/90000,8),source_pts=pts[j]+data[v]['start'],sample_rate=hz,sample_slot=k,kind='real')
    return rows
def label_stem(video_id,j,kind):
    return video_id+('_frame' if kind=='real' else '_render')+f'{j:06d}'
def export_labels(rows,src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    dest_labels=dest/'labels';dest_labels.mkdir(exist_ok=True)
    seen=set()
    with open(dest/'index.csv','w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['id','label_file','kind','video_or_scene','frame_0based','frame_1based','pts_seconds','render_id','source_path','image_file','split','objects','class_ids','class_names'])
        for r in rows:
            real=r['kind']=='real'
            name=Path(r['file']).stem
            v=name[:5] if real else 'sim'
            j=r['frame_index'] if real else r['render_id']
            filename=label_stem(v,j,r['kind'])+'.txt'
            assert filename not in seen,filename
            seen.add(filename)
            lf=src/Path(r['file'].replace('images/','labels/',1)).with_suffix('.txt')
            text=lf.read_text();lines=text.splitlines()
            classes=[o['cls'] for o in r['objects']]
            assert [int(a.split()[0]) for a in lines]==classes and all(len(a.split())==9 for a in lines)
            (dest_labels/filename).write_text(text)
            w.writerow([r['id'],filename,r['kind'],v if real else r['source'],j if real else '',j+1 if real else '',r.get('pts_s',''),'' if real else j,r['source'],r['file'],r['split'],len(classes),' '.join(map(str,classes)),' '.join(names[c] for c in classes)])
    assert len(list(dest_labels.glob('*.txt')))==len(rows)
    (dest/'README.md').write_text('''# RoboMaster 2027 四角 TXT 标签
共 %d 张图，%d 个装甲板。每帧一个 TXT，每个装甲板一行。
文件名示例 5r1_1_frame000146.txt。其中 5r1_1 是源视频编号，frame 后为按播放顺序从 0 开始的原视频帧号，可用 OpenCV 的 CAP_PROP_POS_FRAMES 定位。索引表 index.csv 同时列出从 1 开始的帧号、相对视频起点的实际 PTS 秒数、源文件、数据集图片文件、类别与实例数。文件名中的帧号与数据集中按采样网格生成的图片名不同，使用 index.csv 对照。多块板共享同一个帧号。
如果存在仿真样本，sim_render 后为渲染编号，原视频帧号留空。
每行 9 列为 class_id x1 y1 x2 y2 x3 y3 x4 y4。发光框中心线延长交点，按左上、右上、右下、左下排列。坐标按画面宽、高归一化，适用全幅图。相乘 1920×1080 可还原数据集像素，原片为全幅 3840×2160。没有关节、可见性、边框中心或角度列。实拍标注经教师模型、几何拟合和模型复核，尚未经用户逐张签收。
\n'''%(len(rows),sum(len(r['objects']) for r in rows))+'\n'.join(f'{i} {name}' for i,name in enumerate(names if any(r['kind']=='blender' for r in rows) else names[:8]))+'\n')
def zip_labels(dest):
    out=dest.with_suffix('.zip')
    with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and not p.name.startswith('.'): z.write(p,p.relative_to(dest.parent))
    with ZipFile(out) as z:
        assert not z.testzip()
        print(out,len(z.namelist()),out.stat().st_size)
if __name__=='__main__':
    folder.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(obtain,inventory()))
    if 'check' in sys.argv:
        with ThreadPoolExecutor(2) as pool:list(pool.map(check_video,inventory()))
    else:
        src=Path('outputs/golden')
        dest=Path.home()/'Desktop/RM2027_TXT_500'
        export_labels(attach(json.loads((src/'manifest.json').read_text())),src,dest)
        zip_labels(dest)
