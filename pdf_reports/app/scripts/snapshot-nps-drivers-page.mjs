/**
 * Visual check for NPS-drivers page layout. Requires a running vite dev server
 * (default port 5180; override with BASE_URL).
 */
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const BASE_URL = process.env.BASE_URL || 'http://localhost:5180';
const OUT_DIR = fileURLToPath(new URL('../test-artifacts', import.meta.url));
const OUT = fileURLToPath(new URL('../test-artifacts/nps-drivers-slide.png', import.meta.url));

mkdirSync(OUT_DIR, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1400, height: 1000 },
  deviceScaleFactor: 2,
});
await page.goto(`${BASE_URL}/?label=resolu&id=paradigma`, { waitUntil: 'networkidle' });
await page.waitForSelector('#nps_drivers [data-a4-content="true"]', { timeout: 30_000 });
await page.locator('#nps_drivers').scrollIntoViewIfNeeded();
await page.waitForTimeout(1000);
await page.locator('#nps_drivers [data-a4-content="true"]').screenshot({ path: OUT });
console.log('Wrote', OUT);
await browser.close();
