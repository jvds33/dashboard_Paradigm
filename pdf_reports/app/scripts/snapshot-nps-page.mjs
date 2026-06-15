/**
 * Visual check for NPS slide layout. Requires `npm run dev` (or set BASE_URL).
 */
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const BASE_URL = process.env.BASE_URL || 'http://localhost:5178';
const OUT_DIR = fileURLToPath(new URL('../test-artifacts', import.meta.url));
const OUT = fileURLToPath(new URL('../test-artifacts/nps-slide.png', import.meta.url));

mkdirSync(OUT_DIR, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
await page.goto(`${BASE_URL}/?label=immediator&id=paradigma`, { waitUntil: 'networkidle' });
await page.waitForSelector('#nps', { timeout: 30_000 });
await page.locator('#nps').scrollIntoViewIfNeeded();
await page.waitForTimeout(300);
await page.locator('#nps').screenshot({ path: OUT });
console.log('Wrote', OUT);
await browser.close();
