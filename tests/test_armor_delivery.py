from pathlib import Path
from zipfile import ZipFile
import hashlib,json
import pytest
from delivery.bundle import seal,verify,validate_release_identity,combine_table

def test_pack_reads_back_every_file_and_rejects_symlinks(tmp_path):
    root=tmp_path/'armor';root.mkdir()
    (root/'a').write_text('a text')
    (root/'temp').mkdir()
    (root/'temp/c').write_text('中文文件')
    (root/'temp/link').symlink_to('c')
    out=tmp_path/'archive.zip'
    with pytest.raises(ValueError):seal(root,out)
    (root/'temp/link').unlink()
    (root/'.DS_Store').write_text('ignore')
    (root/'__pycache__').mkdir()
    (root/'__pycache__/a.pyc').write_bytes(b'ignore')
    seal(root,out)
    with ZipFile(out) as z:
        assert set(z.namelist())=={'armor/SHA256SUMS','armor/a','armor/temp/c'}
    assert verify(root,out)==3
    with pytest.raises(FileExistsError):seal(root,out)
    (root/'a').write_text('modified')
    with pytest.raises(ValueError):verify(root,out)

def test_prevent_mixed_release():
    import copy
    cfg={'model':dict(sha256='a'*64,threshold=.22,detector_width=960),'head':'b'*64,'weights':'c'*64,
         'dataset_index_sha256':'d'*64,'split':'val','images':1320,
         'metadata':{'alpha':'1.0','merge':'true','variant':'detail'}}
    test=copy.deepcopy(cfg);test['split']='test'
    chosen=dict(head_sha256='b'*64,sha256='c'*64,width=960,threshold=.22,alpha=1.,merge=True,variant='detail')
    validate_release_identity(cfg,test,chosen)
    for key in ('model','weights','head','dataset_index_sha256','metadata','images'):
        changed=dict(test);changed[key]='mismatch'
        with pytest.raises(ValueError):validate_release_identity(cfg,changed,chosen)
    with pytest.raises(ValueError):validate_release_identity(cfg,test,dict(chosen,threshold=.21))
    with pytest.raises(ValueError):validate_release_identity(cfg,test,dict(chosen,merge=False))

def test_compare_table_bindings():
    main=json.loads(Path('tmp/runs/probes/tuned/results.json').read_text())
    stress=json.loads(Path('tmp/runs/probes/tuned_challenge/results.json').read_text())
    for r in main:r['latency']={'end_to_end_ms':{'p50':1.,'p95':1.3}}
    chosen=main[0]['id']
    out=combine_table(main,stress,[],chosen,'justification')
    assert out['selected']==chosen and len(out['candidates'])==2
    assert out['candidates'][0]['error']>0
    with pytest.raises(ValueError):combine_table(main,{},[],chosen,'justification')
    with pytest.raises(ValueError):combine_table(main,stress,[],'none','justification')
