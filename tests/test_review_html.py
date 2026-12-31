"""Functional tests for the offline annotator. Browser test needs Playwright + Chrome."""
import json
import shutil
from pathlib import Path
import pytest
from scripts.review_html import build

def fixture(tmp_path):
    data = [
        dict(id=i, file=f'images/r{i}.jpg', source='目录/红方/1号/1.mp4', split='train',
             time_s=1.25*i, objects=[dict(cls=0, teacher=.96, q=[[810,705],[899,708],[897,789],[806,786]])])
        for i in [1, 2, 3]
    ]
    data[0]['source'] = '</script><script>alert(0)</script>'
    data[1]['objects'] = []
    data[2]['objects'][0]['cls'] = 5
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(data, ensure_ascii=False))
    (tmp_path/'images').mkdir()
    for item in data:
        (tmp_path/item['file']).touch()
    return path, data

def test_offline(tmp_path):
    path, data = fixture(tmp_path)
    out = build(path)
    assert out == tmp_path/'审阅.html'
    text = out.read_text()
    assert 'images/r1.jpg' in text and 'fetch(' not in text and 'http://' not in text
    assert '</script><script>alert' not in text
    assert 'DINOv3' in text and '左上' in text
    assert build(path).read_text() == text
    (tmp_path/data[1]['file']).unlink()
    with pytest.raises(FileNotFoundError):
        build(path)

@pytest.mark.parametrize(('field','bad'), [('id', 2),('file','../secret.jpg'),('file','https://example.org/abc.jpg'),('objects',[{'cls':8,'q':[[0,0]]*4}]),('objects',[{'cls':0,'q':[[0,0]]*3}]),('objects',[{'cls':0,'q':[[0,0],[3,0],[0,1],[3,3]]}])])
def test_invalid(tmp_path, field,bad):
    path,data=fixture(tmp_path)
    data[0][field]=bad
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        build(path)

def test_chrome(tmp_path):
    pw=pytest.importorskip('playwright.sync_api')
    source=Path('tmp/frames/2r3_1/0012.jpg')
    if not source.exists():
        pytest.skip('Use project sample frames for browser test')
    path,data=fixture(tmp_path)
    for row in data:
        shutil.copyfile(source,tmp_path/row['file'])
    with pw.sync_playwright() as api:
        browser=api.chromium.launch(channel='chrome')
        page=browser.new_page(viewport={'width':1400,'height':900})
        problems=[]
        page.on('pageerror',lambda e:problems.append(str(e)))
        page.goto(build(path).as_uri())
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=3000)
        assert page.locator('#jump').input_value()=='1'
        assert page.locator('#source').inner_text()==data[0]['source']
        page.locator('#whole').click()
        bounds=page.locator('#stage').bounding_box()
        scale=min(bounds['width']/1920,bounds['height']/1080)
        def point(x,y):
            return (bounds['x']+bounds['width']/2+(x-960)*scale,bounds['y']+bounds['height']/2+(y-540)*scale)
        page.mouse.move(*point(810,705))
        page.mouse.down()
        page.mouse.move(*point(817,710))
        page.mouse.up()
        page.locator('#category').select_option('2')
        page.locator('#note').fill('边框微调')
        page.locator('#pass').click()
        assert page.locator('#jump').input_value()=='2'
        page.locator('#add').click()
        for q in data[0]['objects'][0]['q']: page.mouse.click(*point(*q))
        page.keyboard.press('s')
        assert page.locator('#jump').input_value()=='3'
        page.reload()
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=3000)
        assert page.locator('#jump').input_value()=='3'
        with page.expect_download() as download:
            page.locator('#export').click()
        result=json.loads(download.value.path().read_text())
        assert result[0]['review_status']=='approved' and result[0]['edited']
        assert result[0]['objects'][0]['cls']==2 and result[0]['review_note']=='边框微调'
        assert result[0]['objects'][0]['q'][0]==pytest.approx([817,710],abs=2)
        assert result[1]['review_status']=='flagged' and result[1]['objects'][0]['teacher'] is None
        assert result[2]['review_status']=='pending'
        page.locator('#status').select_option('flagged')
        assert page.locator('#jump').input_value()=='2'
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator('#remove').click()
        assert page.locator('#remove').is_disabled()
        page.locator('#undo').click()
        assert not page.locator('#remove').is_disabled()
        page.once('dialog',lambda dialog:dialog.accept())
        page.locator('#load').set_input_files(dict(name="annotations.json",mimeType="application/json",buffer=json.dumps(result).encode()))
        pw.expect(page.locator('#jump')).to_have_value('3',timeout=3000)
        assert page.locator('#save').inner_text()=='本机已保存'
        assert not problems
        browser.close()

def test_wrong_start(tmp_path):
    path, data=fixture(tmp_path)
    obj=data[0]['objects'][0]
    obj['q']=obj['q'][1:]+obj['q'][:1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        build(path)

def test_focus(tmp_path):
    path,data=fixture(tmp_path)
    html=build(path).read_text()
    assert 'id="focus"' in html and '教师分类有分歧' in html
    assert '双板' in html and '几何一致性' in html
