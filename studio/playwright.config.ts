import { defineConfig } from '@playwright/test'

const url = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8770/')
if (url.hostname !== '127.0.0.1' || url.protocol !== 'http:' || url.username || url.password) {
  throw new Error('Browser acceptance requires a loopback HTTP server.')
}
export default defineConfig({
  testDir: './tests',
  timeout: 600_000,
  workers: 1,
  retries: 0,
  reporter: 'list',
  expect: { timeout: 15_000 },
  use: {
    baseURL: url.origin,
    headless: true,
    channel: process.env.PAPERLENS_BROWSER || 'chrome',
    viewport: { width: 1500, height: 950 },
    locale: 'zh-CN',
    screenshot: 'only-on-failure',
    actionTimeout: 15_000,
  },
})
