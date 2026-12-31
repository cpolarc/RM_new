import numpy as np
import pytest
from integration.board2027 import (number_image, choose_orientation, SensorReview,
                                   camera_2027, board_bits, led_audit)
from sim.geometry import PATTERNS
from train_quad import NAMES


def view(pitch,err,angle=0):
    return dict(roll_deg=0.,yaw_deg=angle,pitch_deg=pitch,range_m=2.,mean_error_px=err,gap_px=None)


def test_two_solutions_with_physical_tilt_and_no_ground_truth():
    better=view(-15.,.15,-25.)
    original=dict(view(15.,.12,25.),alternate=better,gap_px=.03)
    choice,why=choose_orientation(original,2,[0.,-1.,0.],None)
    assert choice['pitch_deg']==-15. and why=='mount' and choice['gap_px']==.03
    assert original['pitch_deg']==15. and 'alternate' in original
    assert choose_orientation(original,2,None,None)[0]['pitch_deg']==15.
    assert choose_orientation(original,9,[0.,-1.,0.],None)[0]['pitch_deg']==15.
    assert choose_orientation(original,2,None,better)[1]=='continuity'
    inconsistent=dict(original,alternate=view(-15.,1.1,-25.),gap_px=.98)
    assert choose_orientation(inconsistent,2,[0.,-1.,0.],better)[1]=='reprojection'
    assert choose_orientation(None,2,None,None)==(None,'missing')


def test_scale_preserves_reference_and_does_not_use_video_distance_as_range():
    scales=dict(focal_px={'24':1800.},panel_m=[.102,.09],reference_px=[1920,1080])
    first=camera_2027('焦距24mm、距离≈2m、相机高度≈90cm俯拍/1',scales)
    second=camera_2027('焦距24mm、距离≈3m、相机高度≈60cm平视/2',scales)
    assert first['focal_px']*first['pitch_m']==pytest.approx(1800*.006)
    assert first['focal_px']==second['focal_px']
    assert first['up_camera'] is None and second['up_camera']==[0,-1,0]


def test_unknown_binary_fails():
    with pytest.raises(ValueError):
        number_image('001122')


@pytest.mark.parametrize('cid',range(12))
def test_led_grid_decoding_and_quality(cid):
    b=np.zeros((88,98),dtype='uint8')
    for x,y in PATTERNS['border_xy']:
        x,y=round(x),round(y)
        b[4+5*y:9+5*y,4+5*x:9+5*x]=255
    digit=NAMES[cid].split('_')[1]
    for y,line in enumerate(PATTERNS['glyph_rows'][digit]):
        for x,c in enumerate(line):
            if c=='1':
                b[4+5*y:9+5*y,4+5*x:9+5*x]=255
    raw=np.packbits(b>0).tobytes().hex()
    np.testing.assert_array_equal(number_image(raw),b)
    assert board_bits(b).shape==(16,18)
    result=led_audit(raw)
    assert result['glyph']==digit and result['contrast']>.7 and result['margin']>0
    dark=led_audit(np.packbits(b*0).tobytes().hex())
    assert dark['glyph'] is None


def test_one_step_association_does_not_reuse_lost_boards():
    observer=SensorReview()
    pred=dict(cls=2,q=[[600,500],[640,500],[640,544],[600,544]])
    original=dict(view(15.,.12,25.),alternate=view(-15.,.15,-25.),gap_px=.03)
    def run(src,sec,items,angles):
        return observer.select(src,sec,items,angles,None)
    assert run('a',0,[pred],[original['alternate']])[0][0]['yaw_deg']==-25.
    assert run('a',.033,[pred],[original])[0][0]['yaw_deg']==-25.
    assert run('b',0,[pred],[original])[0][0]['yaw_deg']==25.
    assert run('b',.033,[],[])==([],[])
    assert run('b',.066,[pred],[original])[1]==['reprojection']
    assert run('b',.11,[pred],[None])[0]==[None]


def test_exact_interface_flow_on_blank():
    from integration.board2027 import infer
    class Native:
        def observe(self,image,cars):
            assert cars==[[11,22,33,44]]
            return dict(predictions=[],tdt=[],fyt=[],board_2027=[],inference_ms=11.)
    p=infer(Native(),SensorReview(),np.zeros((1080,1920,3),np.uint8),
            dict(vehicles=[dict(box=[11,22,33,44],score=.7)],car_ms=2.,source='X',source_s=1.,section=2),
            dict(kind='simulation',up_camera=[0,-1,0],focal_px=1800.,pitch_m=.0065))
    assert p['pose']==[] and p['solutions']==[] and p['vehicle_panels']==[[]]
    assert p['fire_command'] is None and p['inference_ms']==11.
    assert 'objects' not in p


def test_up_direction_and_causal_window_reset():
    from integration.board2027 import mount_up
    np.testing.assert_allclose(mount_up(view(-15.,.1,45.)),[0,-1,0],atol=1.e-7)
    obs=SensorReview()
    strong=dict(view(-15.,.10),gap_px=.6,alternate=view(12.,.70))
    weak=dict(view(15.,.2,25.),gap_px=.04,alternate=view(-15.,.24,-25.))
    a=dict(cls=2,q=[[600,500],[640,500],[640,544],[600,544]])
    b=dict(cls=3,q=[[850,500],[890,500],[890,544],[850,544]])
    def step(name,sec,panels,choices):
        return obs.select(name,sec,panels,choices,None)
    step('a',.0,[a],[strong])
    poses,why=step('a',.03,[b],[weak])
    assert why==['upright'] and poses[0]['yaw_deg']==-25.
    assert step('b',.06,[b],[weak])[1]==['reprojection']
    step('b',.09,[a],[strong])
    assert step('b',1.,[b],[weak])[1]==['reprojection']
    step('b',1.03,[a],[strong])
    assert step('b',.8,[b],[weak])[1]==['reprojection']


def test_no_unmeasured_assumptions_for_facilities_or_known_camera():
    strong=dict(view(-15.,.10),gap_px=.6,alternate=view(12.,.70))
    weak=dict(view(15.,.2,25.),gap_px=.04,alternate=view(-15.,.24,-25.))
    q=[[600,500],[640,500],[640,544],[600,544]]
    obs=SensorReview()
    assert obs.select('a',.0,[dict(cls=9,q=q),dict(cls=2,q=q)],[strong,weak],None)[1][1]=='reprojection'
    assert obs.select('b',.0,[dict(cls=3,q=q),dict(cls=9,q=q)],[strong,weak],None)[1][1]=='reprojection'
    assert obs.select('c',.0,[dict(cls=3,q=q),dict(cls=2,q=q)],[strong,weak],[0,-1,0])[1][1]=='mount'


def test_edge_on_branch_requires_independent_evidence():
    from integration.board2027 import edge_on_choice
    p=dict(cls=2,q=[[100,100],[117,100],[117,160],[100,160]])
    spec=dict(view(-42.,.45,-77.),roll_deg=50.,gap_px=.50,alternate=view(-15.,.95,70.))
    previous=view(-15.,.2,65.)
    def check(panel=p,options=spec,prior=previous,up=(0,-1,0)):
        return edge_on_choice(panel,options,up,prior)
    assert check()['yaw_deg']==70.
    assert check(prior=None) is None
    assert check(up=None) is None
    assert check(panel=dict(p,cls=9)) is None
    assert check(panel=dict(p,q=[[100,100],[157,100],[157,160],[100,160]])) is None
    assert check(options=dict(spec,alternate=view(-15.,2.1,70.))) is None
    assert spec['yaw_deg']==-77.
