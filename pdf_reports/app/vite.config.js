import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve, dirname, join, extname } from 'path';
import { existsSync, createReadStream, statSync } from 'fs';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const publicDataDir = resolve(__dirname, 'public', 'data');

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'serve-public-data',
      configureServer(server) {
        server.middlewares.use('/data', (req, res, next) => {
          const urlPath = (req.url || '/').split('?')[0];
          const filePath = join(publicDataDir, urlPath);

          try {
            if (
              filePath.startsWith(publicDataDir) &&
              existsSync(filePath) &&
              statSync(filePath).isFile()
            ) {
              const ext = extname(filePath);
              const mime =
                ext === '.json' ? 'application/json' : 'application/octet-stream';
              res.setHeader('Content-Type', mime);
              createReadStream(filePath).pipe(res);
              return;
            }
          } catch {
            // fall through
          }

          res.writeHead(404, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'Report not found' }));
        });
      },
    },
  ],
  base: '/',
  server: { port: 5177 },
});
