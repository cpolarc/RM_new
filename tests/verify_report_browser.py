"""Offline inspection of exported class-level metrics, predictions and labels."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright,expect

path=Path(sys.argv[1]).resolve()
run=Path('tmp/runs');run.mkdir(exist_ok=True,parents=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1030})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('requestfailed',lambda r:errors.append((r.failure,r.url[:64])))
    page.goto(path.as_uri(),wait_until='load')
    def ready():
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
        assert page.evaluate('''()=>{const c=document.querySelector('canvas'),ctx=c.getContext('2d');return ctx.getImageData(0,0,64,64).data.some((a,i)=>i%4!==3&&a>8)}''')
    ready()
    print(page.locator('header').inner_text(),page.locator('#hero').inner_text().replace('\n',' '))
    page.screenshot(path=str(run/'review_desktop.png'),full_page=True)
    expect(page.locator('#classes tbody tr')).to_have_count(12)
    total=0
    for i in range(12):
        row=page.locator('#classes tbody tr').nth(i)
        label=row.locator('button').inner_text()
        row.locator('button').click();ready()
        expect(page.locator('#sampletitle')).to_contain_text(label)
        cases=page.locator('#cases button')
        for j in range(cases.count()):
            cases.nth(j).click();ready()
            assert page.locator('#id').inner_text().startswith('rm27_')
            total+=1
        assert 'undefined' not in page.locator('#sampleinfo').inner_text()
    for name in ['#pred','#truth']:
        before=page.evaluate("document.querySelector('canvas').toDataURL()")
        page.locator(name).uncheck()
        assert page.evaluate("document.querySelector('canvas').toDataURL()")!=before
    for name in ['#pred','#truth']:page.locator(name).check()
    page.set_viewport_size({'width':390,'height':815})
    page.locator('#classes tbody button').nth(9).click();ready()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.screenshot(path=str(run/'review_mobile.png'))
    assert not errors,errors
    assert 'NaN' not in page.locator('body').inner_text() and 'undefined' not in page.locator('body').inner_text()
    print('desktop and mobile, all 12 categories, examples',total,'on/off layers OK, no errors')
    browser.close()
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome')
    page=browser.new_page(viewport={'width':1360,'height':1060})
    page.goto(path.as_uri())
    if page.locator('#screen').is_visible():
        page.locator('#screen summary').click()
        print('video',page.locator('#counts').inner_text())
        for i in [0,2,1]:
            btn=page.locator('#seek button').nth(i)
            btn.click()
            frame=int(btn.get_attribute('data-frame'))
            page.wait_for_function("""f => {const v=document.querySelector('video');return v.readyState>=2&&!v.seeking&&v.paused&&Math.floor(v.currentTime*30)===f}""",arg=frame,timeout=6000)
            assert page.evaluate("document.querySelector('video').videoWidth")==1920
            print(frame,btn.inner_text(),'OK')
        page.locator('#screen').screenshot(path=str(run/'review_video.png'))
    browser.close()
