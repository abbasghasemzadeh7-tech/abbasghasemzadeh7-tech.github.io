from pathlib import Path
import os
from playwright.sync_api import sync_playwright
site=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'), args=['--no-sandbox'])
 page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
 errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
 page.goto((site/'index.html').as_uri());page.wait_for_selector('.chart-card')
 assert page.locator('.chart-card').count()==22
 assert page.locator('#serviceCards article').count()==9
 page.screenshot(path='/tmp/portfolio-desktop.png')
 page.locator('#source').select_option('Public WDBC'); assert page.locator('.chart-card').count()==8
 page.locator('#source').select_option('All sources');page.locator('#chartSearch').fill('volcano');assert page.locator('.chart-card').count()==1
 page.locator('.expand').click();assert page.locator('#chartDialog').is_visible();assert page.locator('#dialogTitle').inner_text()=='Differential expression volcano'
 with page.expect_download() as download:page.locator('#dialogTools').get_by_role('button',name='Download data and provenance').click()
 assert download.value.suggested_filename=='volcano-synthetic.csv'
 with page.expect_download() as download:page.locator('#dialogTools').get_by_role('button',name='Download plot').click()
 assert download.value.suggested_filename=='volcano.png'
 page.locator('#closeDialog').click();page.locator('#chartSearch').fill('');assert page.locator('.chart-card').count()==22
 page.locator('#language').click();assert page.locator('html').get_attribute('dir')=='rtl';assert page.locator('.chart-card').count()==22
 page.locator('#theme').click();assert page.locator('html').get_attribute('data-theme')=='light';page.screenshot(path='/tmp/portfolio-fa-light.png')
 page.locator('#language').click();page.locator('#theme').click()
 page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(300)
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),page.evaluate('document.documentElement.scrollWidth')
 page.screenshot(path='/tmp/portfolio-mobile.png');page.locator('#menu').click();assert page.locator('#navlinks').is_visible()
 assert not errors,errors
 print('PASS: 22 charts; source/search filters; expanded plot and data; PNG/CSV downloads; RTL; theme; mobile viewport and navigation; no JavaScript errors.')
 b.close()
