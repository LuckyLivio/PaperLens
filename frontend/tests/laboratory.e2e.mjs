import { access, mkdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
const caseId = process.env.PAPERLENS_LAB_TEST_ID || 'laboratory';
if (origin.protocol !== 'http:' || origin.hostname !== '127.0.0.1' || !/^[a-z][a-z0-9-]*$/.test(caseId)) {
  throw new Error('Use a loopback PaperLens service and a simple local test id.');
}
const output = resolve(process.env.PAPERLENS_E2E_OUT || join(root, 'artifacts', 'release', 'after', caseId));
const record = join(output, 'steps.json');
if (await access(record).then(() => true, () => false)) {
  throw new Error('A run with this id already exists. Preserve its logs and use a new PAPERLENS_LAB_TEST_ID.');
}
const temporary = resolve(process.env.PAPERLENS_BROWSER_TEMP || join(root, '.browser-temp'));
await Promise.all([mkdir(output, { recursive: true }), mkdir(temporary, { recursive: true })]);
Object.assign(process.env, { TEMP: temporary, TMP: temporary, TMPDIR: temporary });

const log = { steps: [], external_requests: [], errors: [], started_utc: new Date().toISOString() };
const wait = { timeout: 20_000 };
let browser;
let page;

async function step(name, action) {
  try {
    await action();
    log.steps.push({ name, status: 'pass' });
  } catch (error) {
    log.steps.push({ name, status: 'fail', error: String(error) });
    throw error;
  }
}

try {
  const channel = process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ channel, headless: true });
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, serviceWorkers: 'block' });
  log.browser = { channel, version: browser.version() };
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === origin.origin || url.protocol === 'blob:' || url.protocol === 'data:') return route.continue();
    log.external_requests.push(url.origin);
    return route.abort();
  });
  page = await context.newPage();
  page.on('pageerror', error => log.errors.push(String(error)));
  page.on('console', message => {
    if (message.type() === 'error') log.errors.push(message.text());
  });
  await step('Open the independent Laboratory route and verify checkpoint data', async () => {
    await page.goto(origin.href);
    const received = page.waitForResponse(response => response.url().endsWith('/api/laboratory'), wait);
    await page.getByRole('button', { name: 'Model laboratory', exact: true }).click();
    const response = await received;
    expect(response.ok()).toBeTruthy();
    const lab = await response.json();
    expect(lab.checkpoints.map(model => model.verified_parameters)).toEqual([39489, 39489]);
    expect(lab.checkpoints.map(model => model.verification)).toEqual(['verified', 'verified']);
    expect(lab.checkpoints[0].tensors.map(row => row.name)).toContain('projection.weight');
    log.checkpoint_hashes = lab.checkpoints.map(model => model.sha256);
    await expect(page.getByRole('heading', { name: 'Model Laboratory', exact: true })).toBeVisible(wait);
    await expect(page.getByRole('heading', { name: 'Evidence pipeline' })).toBeVisible();
    await expect(page.getByText('39,489 trainable parameters', { exact: true })).toHaveCount(2);
    await page.screenshot({ path: join(output, 'architecture.png') });
  });
  await step('Switch to a recorded seed and show the measured epoch charts', async () => {
    await page.getByLabel('Training run', { exact: true }).selectOption('uniform_seed23');
    await expect(page.getByRole('img', { name: /Weighted pairwise loss.*seed 23/ })).toBeVisible();
    await expect(page.getByRole('img', { name: /Validation MRR.*seed 23/ })).toBeVisible();
    const section = page.getByRole('region', { name: 'Training runs' });
    await expect(section.locator('p').filter({ hasText: /25,934 triplets/ })).toBeVisible();
    await expect(section.getByText(/checkpoint for each run is the epoch with the highest validation MRR/)).toBeVisible();
    await section.locator('summary').click();
    await expect(section.getByText(/First step gradient L2/)).toBeVisible();
    await section.screenshot({ path: join(output, 'training.png') });
  });
  await step('Verify independent QASPER and qualified PDF results remain distinct', async () => {
    const qasper = page.getByRole('region', { name: 'QASPER holdout' });
    const pdf = page.getByRole('region', { name: 'Real PDF holdout' });
    await expect(qasper.getByText('348 previously unused test papers · 1,113 questions')).toBeVisible();
    await expect(qasper.getByText('+0.0660 MRR · 12.10% relative', { exact: true })).toBeVisible();
    await expect(qasper.getByRole('heading', { name: 'Matched ablations' })).toBeVisible();
    await expect(pdf.getByText(/13 papers appeared in the V2 structured evaluation and 1 in the V1/)).toBeVisible();
    await expect(pdf.getByText(/11 answerable questions without a verified original-page mapping/)).toBeVisible();
    await expect(pdf.getByText(/The interval includes zero. The isolated ranking gain remains uncertain./)).toBeVisible();
    await expect(pdf.getByRole('heading', { name: 'Observed regression' })).toBeVisible();
    const application = page.getByRole('region', { name: 'Application retrieval' });
    await expect(application.getByText(/original V1 0.4040/)).toContainText('0.5872');
    await expect(application.getByText(/Replacing Qwen recall/)).toContainText('includes zero');
    await expect(application.getByText(/First-result complete evidence/)).toContainText('2/9');
    await pdf.screenshot({ path: join(output, 'pdf-holdout.png') });
  });
  await step('Check dark appearance and return to the reader', async () => {
    const theme = page.locator('html');
    if (await theme.getAttribute('data-theme') !== 'dark') await page.getByRole('button', { name: 'Use dark theme' }).click();
    await expect(theme).toHaveAttribute('data-theme', 'dark');
    const architecture = page.getByRole('region', { name: 'PaperRank architecture and checkpoints' });
    await architecture.screenshot({ path: join(output, 'dark-architecture.png') });
    await page.getByRole('button', { name: 'Workbench', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Model Laboratory', exact: true })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Workbench', exact: true })).toHaveAttribute('aria-pressed', 'true');
  });
  expect(log.external_requests).toEqual([]);
  expect(log.errors).toEqual([]);
  log.status = 'pass';
} catch (error) {
  log.status = 'fail';
  log.failure = error instanceof Error ? error.stack : String(error);
  console.error(log.failure);
  process.exitCode = 1;
} finally {
  await browser?.close();
  log.completed_utc = new Date().toISOString();
  await writeFile(record, JSON.stringify(log, null, 2) + '\n', { flag: 'wx' });
}
