"""Release checks, compact tables and SHA-256 verified archiving for the armor detector."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

NAMES={'detail960':'detail','exposure960':'detail · 曝光增强','detail640':'detail · 640 微调',
       'detail4960':'detail4','yolo11n960':'YOLO11n'}
TRAINED={'detail960':823400,'exposure960':823400,'detail640':823400,'detail4960':876988,'yolo11n960':2793164}

def get(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def save(path,data):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def digest(file):
    with Path(file).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def files(root):
    result={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():raise ValueError(f'external link in package {path}')
        name=path.relative_to(root)
        if any(q.startswith('.') or q=='__pycache__' for q in name.parts):continue
        if path.is_file() and path.suffix!='.pyc':
            if '\n' in str(name) or '\\' in str(name):raise ValueError(name)
            result[str(name)]=path
    return result

def manifest(root):
    return ''.join(f'{digest(path)}  {name}\n' for name,path in files(root).items() if name!='SHA256SUMS')

def verify(root,archive):
    if manifest(root)!=(root/'SHA256SUMS').read_text(encoding='utf8'):raise ValueError('file changed after sealing')
    expected=files(root)
    with ZipFile(archive) as z:
        if sorted(z.namelist())!=sorted(f'{root.name}/{p}' for p in expected):raise ValueError('ZIP entry mismatch')
        for name,path in expected.items():
            with z.open(f'{root.name}/{name}') as member:
                if hashlib.file_digest(member,'sha256').hexdigest()!=digest(path):raise ValueError(name)
    return len(expected)

def seal(root,archive):
    root=root.resolve();archive=archive.resolve()
    if not root.is_dir() or root in archive.parents:raise ValueError('pack into a sibling path')
    if archive.exists() or archive.with_suffix(archive.suffix+'.sha256').exists():raise FileExistsError(archive)
    content=manifest(root)
    if not content:raise ValueError('empty source')
    (root/'SHA256SUMS').write_text(content,encoding='utf8')
    partial=archive.with_suffix(archive.suffix+'.partial')
    with ZipFile(partial,'x',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name,file in files(root).items():
            stored=file.suffix.lower() in {'.jpg','.png','.mp4','.npz','.zip'}
            z.write(file,f'{root.name}/{name}',compress_type=ZIP_STORED if stored else ZIP_DEFLATED)
    n=verify(root,partial)
    partial.rename(archive)
    checksum=digest(archive)
    archive.with_suffix(archive.suffix+'.sha256').write_text(f'{checksum}  {archive.name}\n',encoding='utf8')
    return dict(files=n,sha256=checksum,bytes=archive.stat().st_size)

def validate_release_identity(val,test,chosen):
    for key in ('model','weights','head','metadata','dataset_index_sha256','images'):
        if val[key]!=test[key]:raise ValueError('artifact differs on validation and test: '+key)
    if val['images']!=1320 or val['split']!='val' or test['split']!='test':raise ValueError('wrong split coverage')
    m=test['model'];meta=test['metadata']
    for key,value in dict(sha256=test['weights'],head_sha256=test['head'],width=m['detector_width'],
                          threshold=m['threshold'],alpha=float(meta['alpha']),merge=meta['merge']=='true',
                          variant=meta['variant']).items():
        if chosen[key]!=value:raise ValueError('selected configuration mismatch: '+key)

def combine_table(sweep,stress,raw,selected,note):
    byid={r['id']:r for r in sweep}
    if (selected not in byid or len(byid)!=len(sweep) or set(byid)!=set(stress)):
        raise ValueError('comparison set mismatch')
    candidates=[]
    for k,r in byid.items():
        family=Path(r['detector']).parent.name
        condition={c:s['real']['f1'] for c,s in stress[k].items()}
        latency=r['latency']['end_to_end_ms']
        candidates.append(dict(name=NAMES[family],id=k,epoch=r['epoch'],width=r['width'],threshold=r['threshold'],
                  map=r['real']['map50_95'],error=r['real']['mean_px'],sim=r['blender']['map50_95'],
                  ms=latency['p50'],p95=latency['p95'],errors=r['errors'],**condition))
    controls=[dict(name=NAMES[r['weights']],params=TRAINED[r['weights']],epoch=r['epoch'],
                real=r['real']['map50_95'],sim=r['blender']['map50_95'],error=r['real']['mean_px'],
                ms=r['speed']['end_to_end_ms']['p50']) for r in raw]
    return dict(candidates=candidates,raw=controls,selected=selected,note=note)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    print(verify(a.root,a.archive) if a.verify else seal(a.root,a.archive))
if __name__=='__main__':main()
