import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  base: '/research/',
  plugins: [vue()],
  server: { proxy: { '/api': 'http://127.0.0.1:8770' } },
})
