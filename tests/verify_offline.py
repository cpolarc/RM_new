from playwright.sync_api import sync_playwright
from pathlib import Path
import json
path=Path('outputs/golden/审阅.html').resolve()
with sync_playwright() as api:
    browser=api.chromium.launch(channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':900},accept_downloads=True)
    problems=[]
    page.on('pageerror',lambda err:problems.append(str(err)))
    page.on('requestfailed',lambda req:problems.append((req.url,req.failure)))
    page.goto(path.as_uri())
    page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
    page.screenshot(path='tmp/first.png')
    print(page.locator('#progress').inner_text(),page.locator('#source').inner_text())
    page.locator('#pass').click()
    page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
    assert page.locator('#jump').input_value()=='2' 
    page.screenshot(path='tmp/two.png')
    page.locator('#flag').click()
    page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
    page.reload()
    page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
    print(page.locator('#progress').inner_text())
    with page.expect_download() as event:
        page.locator('#export').click()
    data=json.loads(Path(event.value.path()).read_text())
    assert len(data)==500 and data[0]['review_status']=='approved' and data[1]['review_status']=='flagged'
    assert all(a['objects']==b['objects'] for a,b in zip(data,json.loads(path.with_name('manifest.json').read_text())))
    for i in [30,275,499,500]:
        page.locator('#jump').fill(str(i))
        page.locator('#jump').press('Enter')
        page.wait_for_selector('#stage[data-ready="yes"]')
        assert page.locator('#source').inner_text()==data[i-1]['source']
    for focus,count in [('different',137),('multi',166),('far',119)]:
        page.locator('#focus').select_option(focus)
        page.wait_for_selector('#stage[data-ready="yes"]',timeout=5000)
        assert page.locator('#match').inner_text()==f'{count} 张'
    print('filters, export, navigation, save, restore OK')
    n=page.evaluate("""async () => {
        const records=JSON.parse(document.getElementById('manifest').textContent);
        let n=0;
        for(let i=0;i<records.length;i+=5) {
          await Promise.all(records.slice(i,i+5).map(async r=>{
             const im=new Image(); im.src=r.file; await im.decode();
             if(im.naturalWidth===1920 && im.naturalHeight===1080)n++;
          }));
        }
        return n;
    }""")
    print('Chrome offline JPG decode',n,'problems',problems)
    assert n==500 and not problems
    browser.close()
