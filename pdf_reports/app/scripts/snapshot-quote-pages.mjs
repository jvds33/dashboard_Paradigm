import { chromium } from 'playwright';
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 2 });
await page.goto('http://localhost:5180/?label=resolu&id=paradigma', { waitUntil: 'networkidle' });
for (const pid of ['professional','tips']) {
  await page.waitForSelector(`#${pid} [data-a4-content="true"]`, { timeout: 30000 });
  await page.locator(`#${pid}`).scrollIntoViewIfNeeded();
  await page.waitForTimeout(800);
  await page.locator(`#${pid} [data-a4-content="true"]`).screenshot({ path: `test-artifacts/${pid}-page.png` });
}
await browser.close();
console.log('done');
