"""Test the 12-class editor independently of the 500-image version."""
from pathlib import Path
import json
from time import perf_counter
import pytest
from dataset_tools.review import build


def frame(i):
    kind='blender' if i%2 == 0 else 'real'
    split=('test','train','val')[i%3]
    obj=dict(cls=(i-1)%12, q=[[810,705],[899,708],[897,789],[806,786]],teacher=.832)
    objects=[obj]
    if i%8==0:
        objects.append(dict(cls=8, q=[[580,712],[645,701],[650,780],[590,790]],teacher=None))
    return dict(id=i,file=f'images/{split}/p{i}.jpg',kind=kind,split=split,
                source='渲染场景 01' if kind=='blender' else '测试/红方/3号/1.mp4',
                time_s=None if kind=='blender' else i/4,
                frame_index=None if kind=='blender' else 123*i,
                pts_s=None if kind=='blender' else i/4+.002,
                render_id=i if kind=='blender' else None, objects=objects)


def save(root,rows):
    (root/'manifest.json').write_text(json.dumps(rows, ensure_ascii=False),encoding='utf-8')


def fixture(root, n=12, image=None):
    rows=[frame(i) for i in range(1,n+1)]
    for r in rows:
        img=root/r['file']
        img.parent.mkdir(exist_ok=True,parents=True)
        if image:
            img.symlink_to(image)
        else:
            img.touch()
    save(root,rows)
    return rows


def test_build(tmp_path):
    rows=fixture(tmp_path)
    rows[0]['source']='</script><script>alert(0)</script>'
    save(tmp_path,rows)
    page=build(tmp_path)
    assert page==tmp_path/'review.html'
    text=page.read_text(encoding='utf-8')
    assert rows[0]['source'] not in text
    assert '红方基地' in text and '蓝方前哨站' in text
    assert 'fetch(' not in text and 'http://' not in text
    assert 'images/train/p1.jpg' in text and 'indexedDB' in text
    assert build(tmp_path).read_bytes()==text.encode()
    (tmp_path/rows[-1]['file']).unlink()
    with pytest.raises(FileNotFoundError):
        build(tmp_path)


@pytest.mark.parametrize(('key','value'), [('id',2),('id',0),('kind','unknown'),('file','../not.jpg'),('file','https://example.org/abc.jpg'),('file','\\evil'),('objects',[dict(cls=12,q=[[0,0],[2,0],[2,2],[0,2]])]),('objects',[dict(cls=11,q=[[0,0],[2,0],[0,2],[2,2]])])])
def test_invalid(tmp_path,key,value):
    rows=fixture(tmp_path)
    rows[0][key]=value
    save(tmp_path,rows)
    with pytest.raises(ValueError):
        build(tmp_path)


def test_full_chrome(tmp_path):
    pw=pytest.importorskip('playwright.sync_api')
    image=Path('tmp/frames/2r3_1/0012.jpg').resolve()
    if not image.exists():
        image=next(Path('outputs/golden/images').resolve().glob('*.jpg'),None)
    if not image:
        pytest.skip('Supply one local 1920×1080 image')
    rows=fixture(tmp_path,10000,image)
    t=perf_counter()
    editor=build(tmp_path)
    print('build seconds',round(perf_counter()-t,3),'html bytes',editor.stat().st_size)
    with pw.sync_playwright() as api:
        browser=api.chromium.launch(channel='chrome')
        page=browser.new_page(viewport={'width':1366,'height':768})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('requestfailed',lambda r:errors.append(r.failure))
        def wait(i):
            pw.expect(page.locator('#jump')).to_have_value(str(i))
            page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
        def jump(i):
            page.locator('#jump').fill(str(i))
            page.locator('#jump').press('Enter')
            wait(i)
        def download(id):
            with page.expect_download() as d:
                page.locator('#'+id).click()
            return json.loads(d.value.path().read_text())
        def upload(data):
            page.once('dialog',lambda d:d.accept())
            page.locator('#load').set_input_files(dict(name='review.json',mimeType='application/json',buffer=json.dumps(data).encode()))
            pw.expect(page.locator('#hint')).to_contain_text('已导入',timeout=5000)
        t=perf_counter()
        page.goto(editor.as_uri())
        wait(1)
        print('open seconds',round(perf_counter()-t,3))
        assert page.locator('#match').inner_text()=='10000 张'
        assert '帧号' not in page.locator('#desc').inner_text()
        assert '0.250 秒' in page.locator('#name').inner_text()
        assert '00001' in page.locator('#name').inner_text()
        assert '.jpg' not in page.locator('#name').inner_text()
        assert page.locator('#category option').count()==12
        assert page.locator('#save').inner_text()=='本机已保存'
        page.locator('#kind').select_option('blender')
        wait(2)
        assert page.locator('#match').inner_text()=='5000 张'
        assert 'NaN' not in page.locator('#desc').inner_text()
        assert '渲染编号' not in page.locator('#desc').inner_text()
        assert page.locator('#source').inner_text()=='渲染场景 01'
        page.locator('#classFilter').select_option('8')
        wait(8)
        assert page.locator('#match').inner_text()=='1250 张'
        assert page.locator('#items button').count()==2
        assert page.locator('#items button').nth(1).inner_text().endswith('红方基地')
        page.locator('#split').select_option('train')
        wait(16)
        page.locator('#clear').click()
        jump(10000)
        page.locator('#items button').nth(1).click()
        page.locator('#category').select_option('11')
        page.locator('#note').fill('调整第二块装甲板')
        page.locator('#flag').click()
        wait(1)
        page.locator('#whole').click()
        bounds=page.locator('#stage').bounding_box()
        scale=min(bounds['width']/1920,bounds['height']/1080)
        def point(x,y):
            return (bounds['x']+bounds['width']/2+(x-960)*scale,bounds['y']+bounds['height']/2+(y-540)*scale)
        page.mouse.move(*point(810,705))
        page.mouse.down()
        page.mouse.move(*point(817,710))
        page.mouse.up()
        page.keyboard.press('a')
        wait(2)
        pw.expect(page.locator('#save')).to_have_text('本机已保存')
        assert page.evaluate('() => JSON.stringify(localStorage).length')<2000
        page.reload()
        wait(2)
        assert page.locator('#progress').inner_text()=='已审 2 / 10000 · 存疑 1'
        delta=download('changes')
        assert len(delta['rows'])==2 and len(json.dumps(delta))<3000
        allrows=download('export')
        assert len(allrows)==10000 and allrows[0]['review_status']=='approved'
        assert allrows[0]['objects'][0]['q'][0]==pytest.approx([817,710],abs=2)
        assert allrows[-1]['objects'][0]==rows[-1]['objects'][0]
        assert allrows[-1]['objects'][1]['cls']==11 and allrows[-1]['edited']
        assert allrows[-1]['review_note']=='调整第二块装甲板'
        assert allrows[2]['objects']==rows[2]['objects']
        jump(10000)
        page.once('dialog',lambda d:d.accept())
        page.locator('#reset').click()
        upload(delta)
        jump(10000)
        assert page.locator('#items button').nth(1).inner_text().endswith('蓝方前哨站')
        older=allrows[2].copy()
        older.update(file='images/p3.jpg',id=3,review_status='approved',review_note='500 中确认')
        older.pop('kind')
        upload([older])
        jump(3)
        assert page.locator('#badge').inner_text()=='已通过'
        assert page.locator('#note').input_value()=='500 中确认'
        pw.expect(page.locator('#save')).to_have_text('本机已保存')
        entries=page.evaluate('''async()=>await new Promise(resolve=>{
            const req=db.transaction('changes').objectStore('changes').getAll();
            req.onsuccess=()=>resolve(req.result);
        })''')
        assert len(entries)==3
        assert entries[1]=={'id':3,'note':'500 中确认','status':'approved'}
        assert all('source' not in item and 'file' not in item for item in entries)
        assert not errors
        browser.close()


def test_import_original_500_into_numbered_frames(tmp_path):
    """Exercise actual legacy names, edited objects, and all-or-nothing validation."""
    pw=pytest.importorskip('playwright.sync_api')
    old=Path('outputs/golden').resolve()
    if not (old/'manifest.json').is_file():
        pytest.skip('Needs original 500-image manifest and photos')
    records=json.loads((old/'manifest.json').read_text())
    assert len(records)==500
    numbered=[]
    for r in records:
        renamed=f"images/{r['split']}/rm27_{r['id']:05}.jpg"
        numbered.append({**r,'file':renamed,'kind':'real'})
        target=tmp_path/renamed
        target.parent.mkdir(exist_ok=True,parents=True)
        target.symlink_to(old/r['file'])
        r.update(review_status='approved',review_note='',edited=False)
    save(tmp_path,numbered)
    page_path=build(tmp_path)
    records[0].update(edited=True,review_note='来自旧版')
    records[0]['objects'][0]['q'][0][0]+=0.25
    with pw.sync_playwright() as api:
        browser=api.chromium.launch(channel='chrome')
        page=browser.new_page()
        page.goto(page_path.as_uri())
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
        def import_data(incoming):
            page.locator('#load').set_input_files(dict(name='old.json',mimeType='application/json',
                                                      buffer=json.dumps(incoming).encode()))
        page.once('dialog',lambda d:d.accept())
        import_data(records)
        pw.expect(page.locator('#hint')).to_contain_text('已导入 500 张')
        assert page.locator('#progress').inner_text()=='已审 500 / 500 · 存疑 0'
        assert page.locator('#note').input_value()=='来自旧版'
        with page.expect_download() as download:
            page.locator('#export').click()
        result=json.loads(download.value.path().read_text())
        assert result[0]['edited'] and result[0]['objects']==records[0]['objects']
        assert result[0]['file']=='images/train/rm27_00001.jpg'
        assert all(r['review_status']=='approved' and r['kind']=='real' for r in result)
        check=page.evaluate("""variants=>variants.map(v=>{
            try {checkImport(v);return true} catch(e){return false}
        })""",[
            [records[0]],
            [{**records[0],'id':2}],
            [{**records[0],'source':records[1]['source']}],
            [{**records[0],'time_s':records[0]['time_s']+.25}],
            [{**records[0],'file':'images/5r1_1_0125.jpg'}],
            [{**records[0],'file':'images/5b1_1_0124.jpg'}],
            [{**records[0],'file':'images/../images/5r1_1_0124.jpg'}],
            [{**records[0],'file':'images/old.jpg'}],
            [records[0],records[0]],
            [{**records[0],'review_status':'pending','edited':False,'review_note':''},records[0]],
        ])
        assert check==[True]+[False]*9
        import_data([{**records[0],'review_note':'不能写入'},{**records[1],'source':'错误视频'}])
        pw.expect(page.locator('#hint')).to_contain_text('导入失败')
        assert page.locator('#note').input_value()=='来自旧版'
        page.locator('#focus').select_option('far')
        assert page.locator('#match').inner_text()=='119 张'
        browser.close()
