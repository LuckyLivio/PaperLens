import { defineConfig } from 'vite';
import { cpSync, createReadStream, existsSync } from 'node:fs';
import { resolve } from 'node:path';

const pdfAssets = ['cmaps', 'standard_fonts', 'iccs'];

export default defineConfig({
  plugins: [
    {
      name: 'local-pdf-support-files',
      configureServer(server) {
        server.middlewares.use('/pdf-assets', (request, response, next) => {
          const match = /^\/(cmaps|standard_fonts|iccs)\/([\w.-]+)$/.exec(request.url ?? '');
          if (!match || match[2] === '..') return next();
          const source = resolve('node_modules/pdfjs-dist', match[1], match[2]);
          if (!existsSync(source)) return next();
          createReadStream(source).pipe(response);
        });
      },
      closeBundle() {
        for (const name of pdfAssets) {
          const source = resolve('node_modules/pdfjs-dist', name);
          if (existsSync(source)) {
            cpSync(source, resolve('dist/pdf-assets', name), { recursive: true });
          }
        }
      },
    },
  ],
  build: {
    rolldownOptions: {
      output: {
        assetFileNames(asset) {
          // Windows may map .mjs to text/plain. A JS extension keeps strict MIME checks enabled.
          if (asset.names.some(name => name.endsWith('pdf.worker.min.mjs'))) {
            return 'assets/pdf.worker-[hash].js';
          }
          return 'assets/[name]-[hash][extname]';
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    proxy: {
      '/api': 'http://127.0.0.1:8765',
    },
  },
});
