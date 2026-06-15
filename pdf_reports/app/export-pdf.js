import { chromium } from 'playwright';
import { PDFDocument } from 'pdf-lib';
import { createServer } from 'http';
import { readFileSync, writeFileSync, existsSync, mkdirSync, statSync } from 'fs';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';
import { dirname, resolve, join, extname } from 'path';
import { parseArgs } from 'node:util';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const DIST_DIR = resolve(__dirname, 'dist');
const OUTPUT_DIR = resolve(__dirname, 'output');
const A4_LANDSCAPE_PT = { width: 841.89, height: 595.28 };
const A4_PORTRAIT_PT = { width: 595.28, height: 841.89 };

const MIME_TYPES = {
  '.html': 'text/html',
  '.js': 'application/javascript',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.json': 'application/json',
};

const { values: opts } = parseArgs({
  strict: true,
  allowPositionals: false,
  options: {
    build: { type: 'boolean', short: 'b', default: false },
    id: { type: 'string', short: 'i', default: 'demo' },
    label: { type: 'string', short: 'l', default: 'immediator' },
    output: { type: 'string', short: 'o', default: OUTPUT_DIR },
  },
});

function formatTime(ms) {
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function startStaticServer(dir, port = 0) {
  return new Promise((res) => {
    const server = createServer((req, resp) => {
      const urlPath = req.url.split('?')[0];
      let filePath = join(dir, urlPath);

      try {
        if (!existsSync(filePath) || !statSync(filePath).isFile()) {
          filePath = join(dir, 'index.html');
        }
      } catch {
        filePath = join(dir, 'index.html');
      }

      try {
        const ext = extname(filePath);
        const mime = MIME_TYPES[ext] || 'application/octet-stream';
        const data = readFileSync(filePath);
        resp.writeHead(200, { 'Content-Type': mime });
        resp.end(data);
      } catch {
        resp.writeHead(500);
        resp.end('Error');
      }
    });
    server.listen(port, '127.0.0.1', () => {
      res({ server, port: server.address().port });
    });
  });
}

async function waitForReportRender(page) {
  await page.waitForSelector('[data-a4-content="true"]', { timeout: 15000 });
  await page
    .waitForFunction(() => document.fonts?.status === 'loaded', null, { timeout: 10000 })
    .catch(() => {});
  await page.waitForTimeout(1200);
  await page.evaluate(() => {
    const nav = document.querySelector('nav');
    if (nav) nav.style.display = 'none';
  });
}

async function captureReportPages(page, url, label, id) {
  const reportUrl = `${url}/?label=${encodeURIComponent(label)}&id=${encodeURIComponent(id)}`;
  console.log(`Rendering ${label}_${id}...`);

  const start = Date.now();
  await page.goto(reportUrl, { waitUntil: 'networkidle' });
  await waitForReportRender(page);

  const sections = await page.$$('[data-a4-content="true"]');
  if (!sections.length) {
    throw new Error(`No A4 pages found for ${label}_${id}`);
  }

  const pages = [];
  for (const section of sections) {
    const buffer = await section.screenshot({ type: 'png' });
    const orientation = await section.getAttribute('data-orientation');
    pages.push({ buffer, orientation: orientation || 'landscape' });
  }

  console.log(`  Captured ${pages.length} page(s) in ${formatTime(Date.now() - start)}`);
  return pages;
}

async function createPdfFromPages(pages) {
  const pdf = await PDFDocument.create();

  for (const { buffer, orientation } of pages) {
    const pageSize = orientation === 'portrait' ? A4_PORTRAIT_PT : A4_LANDSCAPE_PT;
    const image = await pdf.embedPng(buffer);
    const page = pdf.addPage([pageSize.width, pageSize.height]);

    const scale = Math.min(pageSize.width / image.width, pageSize.height / image.height);
    const width = image.width * scale;
    const height = image.height * scale;
    const x = (pageSize.width - width) / 2;
    const y = (pageSize.height - height) / 2;

    page.drawImage(image, { x, y, width, height });
  }

  return pdf.save();
}

async function main() {
  const totalStart = Date.now();

  if (opts.build) {
    console.log('Building app (vite build)...\n');
    execSync('npx vite build', { cwd: __dirname, stdio: 'inherit' });
    console.log();
  }

  if (!existsSync(resolve(DIST_DIR, 'index.html'))) {
    console.error('Error: dist/index.html not found. Run with --build first.');
    process.exit(1);
  }

  const outputDir = resolve(opts.output);
  mkdirSync(outputDir, { recursive: true });

  const { server, port } = await startStaticServer(DIST_DIR);
  const url = `http://127.0.0.1:${port}`;
  console.log(`Serving dist at ${url}`);

  const browser = await chromium.launch();

  try {
    const context = await browser.newContext({
      viewport: { width: 1300, height: 1000 },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();

    const pages = await captureReportPages(page, url, opts.label, opts.id);
    const pdfBytes = await createPdfFromPages(pages);

    const outputPath = resolve(outputDir, `${opts.label}_${opts.id}.pdf`);
    writeFileSync(outputPath, pdfBytes);
    console.log(`  Saved: ${outputPath}`);
    console.log(`\nDone in ${formatTime(Date.now() - totalStart)}`);
  } finally {
    await browser.close().catch(() => {});
    server.close();
  }
}

main().catch((err) => {
  console.error(`Error: ${err.message}`);
  process.exit(1);
});
