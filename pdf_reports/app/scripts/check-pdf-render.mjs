import { chromium } from 'playwright';
const browser = await chromium.launch();
const page = await browser.newPage({ deviceScaleFactor: 2 });
await page.goto('http://localhost:5180/?label=resolu&id=paradigma', { waitUntil: 'networkidle' });
await page.waitForSelector('[data-a4-content="true"]', { timeout: 15000 });
await page.evaluate(() => document.fonts?.ready);
await page.waitForTimeout(1500);
const result = await page.evaluate(() => {
  const out = {};
  for (const id of ['professional', 'tips']) {
    const sec = document.querySelector('#' + id);
    if (!sec) { out[id] = {found:false}; continue; }
    const lis = sec.querySelectorAll('ul li');
    out[id] = {
      total: lis.length,
      hidden: Array.from(lis).filter(li=>li.style.visibility==='hidden').length,
    };
  }
  return out;
});
console.log(JSON.stringify(result, null, 2));
await page.locator('#professional').scrollIntoViewIfNeeded();
await page.waitForTimeout(500);
await page.locator('#professional [data-a4-content="true"]').screenshot({ path: 'test-artifacts/professional-pdf-context.png' });
await browser.close();
