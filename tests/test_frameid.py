from dataset_tools.frameid import map_slots,label_stem,export_labels
from pathlib import Path
import json
def test_timestamps_and_boundary():
    # At 120 Hz the exact half-way sample belongs to the following 4 Hz slot.
    assert map_slots([750*i for i in range(60)],4,2)==[14,44]
    assert map_slots([749*i for i in range(60)],4,2)==[15,45]
    assert map_slots([1500*i for i in range(60)],4,4)==[7,22,37,52]
def test_names():
    assert label_stem('5r1_1',146,'real')=='5r1_1_frame000146'
    assert label_stem('demo',220,'blender')=='demo_render000220'
def test_export(tmp_path):
    src=tmp_path/'src'
    (src/'labels').mkdir(parents=True)
    (src/'labels'/'2b7_1_0000.txt').write_text('7 0 0 1 0 1 1 0 1\n')
    r=dict(id=1,file='images/2b7_1_0000.jpg',kind='real',frame_index=15,source='a/test.mp4',split='train',pts_s=.125,objects=[{'cls':7}])
    export_labels([r],src,tmp_path/'dest')
    assert (tmp_path/'dest/labels/2b7_1_frame000015.txt').is_file()
    assert '2b7_1_frame000015.txt' in (tmp_path/'dest/index.csv').read_text()
