"""Offline file-mode integration test in an isolated, disposable Chromium profile."""
import json,time
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path('outputs/RM2027_Armor10K')
actual=json.loads((root/'manifest.json').read_text())
old=json.loads(Path('outputs/golden/manifest.json').read_text())
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='chrome')
    page=b.new_page(viewport={'width':1440,'height':900},accept_downloads=True)
    failures=[]
    page.on('pageerror',lambda e:failures.append(str(e)))
    page.on('requestfailed',lambda e:failures.append((e.failure,e.url)))
    def ready():
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=12000)
    start=time.monotonic();page.goto((root/'review.html').resolve().as_uri());ready()
    print('opened',round(time.monotonic()-start,2),page.locator('#progress').inner_text())
    page.screenshot(path='tmp/expansion/first_10k.png')
    def count(filter,val,num):
        page.locator('#clear').click();page.locator('#'+filter).select_option(str(val));ready()
        expect(page.locator('#match')).to_have_text(f'{num} 张')
    for cid in range(12):
        count('classFilter',cid,900 if cid<8 else 700)
        assert int(page.locator('#category').input_value())==cid
    print('12 classes passed')
    page.screenshot(path='tmp/expansion/station_10k.png')
    for s,n in [('train',7360),('val',1320),('test',1320)]:count('split',s,n)
    for s,n in [('real',7200),('blender',2800)]:count('kind',s,n)
    count('focus','multi',3021)
    page.locator('#clear').click()
    for i in (1,500,501,4972,7200,7201,9999,10000):
        page.locator('#jump').fill(str(i));page.locator('#jump').press('Enter');ready()
        assert page.locator('#source').inner_text()==actual[i-1]['source']
    for row in old:row.update(review_status='approved',review_note='',edited=False)
    page.once('dialog',lambda d:d.accept())
    page.locator('#load').set_input_files(dict(name='gold.json',mimeType='application/json',buffer=json.dumps(old).encode()))
    expect(page.locator('#hint')).to_contain_text('已导入')
    ready()
    assert page.locator('#jump').input_value()=='501'
    page.locator('#flag').click();ready()
    expect(page.locator('#save')).to_have_text('本机已保存')
    page.reload();ready()
    with page.expect_download() as e:page.locator('#changes').click()
    dif=json.loads(Path(e.value.path()).read_text())
    assert len(dif['rows'])==501 and dif['rows'][-1]['review_status']=='flagged'
    print('legacy 500, persistence, change export OK')
    count_ok=0
    for offset in range(0,10000,250):
        n=page.evaluate('''async offset=>{
          let n=0;
          for(let i=offset;i<offset+250;i+=5){
            await Promise.all(source.slice(i,i+5).map(async r=>{
              const im=new Image();im.src=r.file;await im.decode();
              if(im.naturalWidth===1920&&im.naturalHeight===1080)n++;
            }))
          }
          return n
        }''',offset)
        count_ok+=n
        if count_ok%1000==0:print('decoded',count_ok,round(time.monotonic()-start,1))
    assert count_ok==10000 and not failures,failures[:3]
    print('browser verified 10000',len(failures),'errors')
    b.close()
