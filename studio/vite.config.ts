import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  base: '/research/',
  plugins: [vue()],
  // Windows can serve .mjs as text/plain. Keep module MIME checks enabled.
  build: { rolldownOptions: { output: {
    assetFileNames: asset => asset.names.some(name => name.endsWith('pdf.worker.min.mjs'))
      ? 'assets/pdf.worker-[hash].js' : 'assets/[name]-[hash][extname]',
  } } },
  server: { proxy: { '/api': 'http://127.0.0.1:8770', '/pdf-assets': 'http://127.0.0.1:8770' } },
})
