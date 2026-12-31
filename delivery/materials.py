"""Assemble checked source, training records and paired examples for the frozen detector."""
from pathlib import Path
import json,shutil
from .bundle import get,save,digest,TRAINED,combine_table,validate_release_identity
from train_quad import NAMES as CLASSES

WORK=Path('tmp/runs')
LAB=WORK/'final'
SWEEP=LAB/'finals'
REL=SWEEP/'release'
DATA=Path('outputs/RM2027_Armor10K')
ROOT=Path('outputs/RM2027_Armor11')
EXTRA=Path('outputs/RM2027_GlyphCalibration')
INITIAL='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
DATAID='39ed51e7154c16b194bec54975ca3b5666606404e0bc4c68889c7db5dd03ebcf'
ZIPID='172b8d1a2fde8869f87081cdc61bee789af28438534ddc956be13dc944595e37'
RUNS=['detail960','yolo11n960','detail4960','detail640','exposure960','glyph','glyph_b']
VIDEO='RM2027_四角检测_独立测试.mp4'

def copy(src,dest):
    src=Path(src);dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if digest(src)!=digest(dest):raise FileExistsError(dest)
    else:shutil.copyfile(src,dest)
    if digest(src)!=digest(dest):raise ValueError(dest)

def copy_common(root):
    if digest(DATA/'SHA256SUMS')!=DATAID:raise ValueError('wrong training data')
    if digest('tmp/gpu_setup/yolo11n.pt')!=INITIAL:raise ValueError('wrong initial weights')
    if digest(EXTRA/'supplement.npz')!=get(EXTRA/'quality.json')['sha256']:raise ValueError('supplement mismatch')
    for src in sorted(Path('train_quad').glob('*.py')):copy(src,root/src)
    for name in ['requirements_cpu.txt','requirements_gpu.txt','check_files.py']:
        copy(Path('delivery')/name,root/name)
    copy(Path('delivery/retrain.sh'),root/'reproduction/retrain.sh')
    copy('tmp/gpu_setup/yolo11n.pt',root/'reproduction/yolo11n.pt')
    for f in ('README.md','index.csv','quality.json','supplement.npz'):copy(EXTRA/f,root/'reproduction'/EXTRA.name/f)
    copy(LAB/'jobs/Ultralytics-LICENSE.txt',root/'reproduction/Ultralytics-LICENSE.txt')
    copy('docs/experiment.md',root/'evidence/experiment.md')
    copy(DATA/'classes.txt',root/'classes.txt')
    copy(DATA/'sources.csv',root/'evidence/sources.csv')
    copy(LAB/'jobs/code_v1.sha256',root/'evidence/training/initial_code.sha256')
    for f in sorted((LAB/'jobs/code_v1').glob('*.py')):
        copy(f,root/'reproduction/initial_source/train_quad'/f.name)
    for f in ['__init__.py','report.html','review_report.py','video_audit.py']:
        copy(Path('delivery')/f,root/'delivery'/f)

def add_examples(root):
    samples=[]
    metadata=get(DATA/'manifest.json')
    for cid,name in enumerate(CLASSES):
        subset=[d for d in metadata if d['split']=='val' and d['objects'][0]['cls']==cid]
        item=subset[len(subset)//2]
        filename=f'{cid:02d}_{name}.jpg'
        copy(DATA/item['file'],root/'examples'/filename)
        samples.append(dict(cls=cid,name=filename,id=item['id'],split='val',file=item['file'],
                            references=[dict(cls=d['cls'],q=d['q']) for d in item['objects']]))
    save(root/'evidence/example_sources.json',samples)
    return samples

def add_run(root,trainer):
    glyph=trainer.startswith('glyph')
    source=(WORK if glyph else LAB)/'runs'/trainer
    path=root/'reproduction/runs'/trainer
    cfg=get(source/'config.json')
    fields=['config.json']
    if glyph:
        fields+=['glyph.pt','history.json']
        win=get(source/'history.json')[-1]['best']
        params=cfg['parameters']
        if trainer=='glyph_b' and cfg['extra_sha256']!=digest(EXTRA/'supplement.npz'):raise ValueError('supplement')
    else:
        fields+=['best.pt','last.pt','done.json','best_val.json','environment.json',f"val_{cfg['epochs']:03d}.json"]
        win=get(source/'done.json')['best_epoch']
        params=get(source/'environment.json')['parameters']
        if cfg['dataset_index_sha256']!=DATAID or cfg['smoke'] or params!=TRAINED[trainer]:raise ValueError(trainer)
        if 'initial_sha256' in cfg and cfg['initial_sha256']!=digest(LAB/'runs/detail960/last.pt'):
            raise ValueError('warm-start provenance')
    hashes={}
    for f in fields:
        copy(source/f,path/f)
        if f.endswith('.pt'):hashes[f]=digest(source/f)
    rows=[json.loads(s) for s in (LAB/'jobs'/f'{trainer}.log').read_text().splitlines() if s.startswith('{')]
    events=[r['epoch'] for r in rows if r['event'] in ('epoch','roi_epoch')]
    if events!=list(range(1,cfg['epochs']+1)) or rows[-1]['event'] not in ('done','roi_done'):raise ValueError('incomplete training')
    if not glyph and any(r.get('images')!=7360 for r in rows if r['event']=='epoch'):raise ValueError('missing training samples')
    dest=root/'evidence/training'/f'{trainer}.jsonl'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    return dict(run=trainer,epochs=cfg['epochs'],best=win,start=rows[0]['utc'],end=rows[-1]['utc'],
                parameters=params,sha256=hashes)

def build_selected(root,selected,note):
    sweep=get(SWEEP/'compare/results.json')
    stress=get(SWEEP/'challenge/results.json')
    raw=get(SWEEP/'raw960/results.json')
    if len(sweep)!=30 or len(raw)!=3:raise ValueError('incomplete model selection')
    all_runs={name:add_run(root,name) for name in RUNS}
    save(root/'evidence/training/summary.json',all_runs)
    for r in sweep:
        for field,d in [('detector','sha256'),('head','head_sha256')]:
            if digest(root/'reproduction'/r[field])!=r[d]:raise ValueError('checkpoint changed')
    chosen=next(r for r in sweep if r['id']==selected)
    table=combine_table(sweep,stress,raw,selected,note)
    # Present one row per training run and input width in the visible table.
    # Retain both checkpoints, all metrics and all degradation modes separately.
    save(root/'evidence/all_combinations.json',table)
    byid={r['id']:r for r in table['candidates']}
    shown=[]
    for run in RUNS[:5]:
        for width in (640,960,1280):
            rows=[r for r in sweep if Path(r['detector']).parent.name==run and r['width']==width]
            if len(rows)!=2:raise ValueError('expected best + last for each variant')
            best=max(rows,key=lambda r:(r['id']==selected,r['objective']))
            shown.append(byid[best['id']])
    table['candidates']=shown
    save(root/'evidence/selection.json',table)
    for f in ['compare/results.json','raw960/results.json','challenge/results.json','challenge/protocol.json','code.sha256']:
        copy(SWEEP/f,root/'evidence'/f)
    for f in ('val_report.json','at_025.json','sweep.json'):
        copy(SWEEP/'compare'/selected/f,root/'evidence/compare'/f)
    val=get(REL/'val/summary.json');test=get(REL/'test/summary.json')
    validate_release_identity(val,test,chosen)
    if test['model']['sha256']!=digest(REL/'armor.onnx') or test['dataset_index_sha256']!=DATAID:
        raise ValueError('evaluation provenance')
    for sp in ('val','test'):
        path=REL/sp
        if get(path/'identity.json')!=test['model']:raise ValueError('frozen identity mismatch')
        for f in sorted(path.glob('*.json')):copy(f,root/'evidence'/sp/f.name)
    copy(REL/'armor.onnx',root/'armor.onnx')
    copy(root/'reproduction'/chosen['detector'],root/'weights/detector.pt')
    copy(root/'reproduction'/chosen['head'],root/'weights/glyph.pt')
    release={k:test[k] for k in ('model','metadata','weights','head','dataset_index_sha256')}
    release.update(candidate=chosen['id'],detector=chosen['detector'],glyph=chosen['head'],epoch=chosen['epoch'],
                dataset_zip_sha256=ZIPID,classes=CLASSES,parameters_after_folding=chosen['parameters'])
    save(root/'release.json',release)
    return release
