from pathlib import Path
import json,hashlib
import pytest
from train_quad.predict import load_release,predict_records
from train_quad.video_predict import recordings

def fake(im):
    return [dict(cls=2,score=.88,q=[[2,3],[24,3],[24,21],[2,21]])]

def test_full_frame_and_a_real_video(tmp_path):
    root=Path('outputs/RM2027_Armor10K')
    images=sorted((root/'images/val').glob('*.jpg'))
    assert len(images)==1320
    for i in [0,1]:(tmp_path/images[i].name).write_bytes(images[i].read_bytes())
    got=list(predict_records(fake,tmp_path))
    assert len(got)==2 and got[0]['width']==1920
    assert got[1]['detections'][0]['name']=='red_4'
    clip=Path((recordings(root,Path.home()/'Downloads/新装甲板视频素材-无声音'))[1]['path'])
    out=list(predict_records(fake,clip,limit=3))
    assert len(out)==3 and out[2]['frame_index']==2 and out[0]['time_s']<=out[1]['time_s']
    assert out[0]['width']==3840 and out[0]['order']==['TL','TR','BR','BL']
    with pytest.raises(ValueError):list(predict_records(fake,tmp_path,limit=-1))
    with pytest.raises(FileNotFoundError):list(predict_records(fake,tmp_path/'no_image.jpg'))

def test_release_pin_checks_content_and_metadata(tmp_path):
    p=tmp_path/'armor.onnx'
    p.write_bytes(b'wrong')
    spec={'model':{'sha256':'0'*64,'threshold':.48,'detector_width':960}}
    (tmp_path/'release.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='digest'):load_release(tmp_path)
    with pytest.raises(ValueError):load_release(tmp_path,'missing')
    demo=Path('tmp/runs/probes/motion/detail54_b.onnx')
    if demo.is_file():
        p.write_bytes(demo.read_bytes())
        spec['model']['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        (tmp_path/'release.json').write_text(json.dumps(spec))
        with pytest.raises(ValueError,match='settings'):load_release(tmp_path)
        spec['model']['threshold']=.18
        (tmp_path/'release.json').write_text(json.dumps(spec))
        loaded=load_release(tmp_path)
        assert loaded.threshold==.18 and loaded.width==960
