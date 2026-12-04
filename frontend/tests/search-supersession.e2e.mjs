// Delay delivery of the real server's HTTP response in Chromium. No response
// body is provided by this test. Run serially with the question matrix.
import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { base, choose, documents, openBrowser, openDocument, out, questions, slow, write } from './answer-presentation-lib.mjs';

const { browser, page } = await openBrowser();
const session = await page.context().newCDPSession(page);
const endpoint = base.origin + '/api/documents/' + documents.A[1] + '/search';
const question = page.getByLabel('Question', {exact: true});
const submit = page.getByRole('button', {name: 'Search', exact: true});
const checks = [];
const queries = [];
let waiting;
page.on('request', request => {
  if (request.url() === endpoint && request.method() === 'POST') queries.push(request.postDataJSON().query);
});
session.on('Fetch.requestPaused', event => {
  if (waiting && JSON.parse(event.request.postData).query === questions.A2) {
    waiting.resolve(event);
    waiting = undefined;
  } else {
    session.send('Fetch.continueRequest', {requestId: event.requestId}).catch(() => {});
  }
});

async function delayRealResult() {
  await choose(page, 'Precision', false);
  await question.fill(questions.A2);
  const result = Promise.withResolvers();
  waiting = result;
  await submit.click();
  const timeout = setTimeout(() => result.reject(Error('The local A2 response never arrived')), slow.timeout);
  let event;
  try { event = await result.promise; } finally { clearTimeout(timeout); }
  expect(event.responseStatusCode).toBe(200);
  return async () => {
    try {
      await session.send('Fetch.continueRequest', {requestId: event.requestId});
    } catch (error) {
      // A fetch aborted in the renderer can already be gone from Chromium.
      if (!/Invalid InterceptionId|Invalid requestId/i.test(String(error))) throw error;
    }
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  };
}

async function checkCleared() {
  await expect(page.getByTestId('key-answer')).toHaveCount(0);
  await expect(page.getByTestId('evidence-result')).toHaveCount(0);
  await expect(page.getByRole('button', {name: 'Searching…', exact: true})).toHaveCount(0);
}

try {
  await openDocument(page, 'A');
  await session.send('Fetch.enable', {patterns: [{urlPattern: endpoint, requestStage: 'Response'}]});
  const releaseQuestion = await delayRealResult();
  await question.focus();
  await question.press('Control+a');
  await session.send('Input.imeSetComposition', {text: 'How does', selectionStart: 8, selectionEnd: 8});
  await session.send('Input.insertText', {text: questions.A3});
  await expect(question).toHaveValue(questions.A3);
  await checkCleared();
  const finished = page.waitForResponse(response => response.url() === endpoint
    && response.request().postDataJSON().query === questions.A3, slow);
  await question.press('Control+Enter');
  const current = await (await finished).json();
  await expect(page.getByTestId('evidence-result').first()).toHaveAttribute('data-paragraph-id', current.results[0].paragraph_id);
  await releaseQuestion();
  await expect(page.getByTestId('evidence-result').first()).toHaveAttribute('data-paragraph-id', current.results[0].paragraph_id);
  await expect(page.getByTestId('key-answer')).toHaveAttribute('data-status', current.answer.status);
  expect(await page.locator('[data-testid="answer-item"] .answer-text').allTextContents()).toEqual(current.answer.items.map(item => item.text));
  expect(queries).toEqual([questions.A2, questions.A3]);
  checks.push('IME editing and resubmission preserve only the latest real response');

  const releaseMode = await delayRealResult();
  await page.getByRole('button', {name: 'Quick', exact: true}).click();
  await releaseMode();
  await checkCleared();
  await expect(page.getByRole('button', {name: 'Quick', exact: true})).toHaveAttribute('aria-pressed', 'true');
  checks.push('changing reading mode discards the old response');

  const releaseAssembly = await delayRealResult();
  const advanced = page.getByRole('button', {name: 'Advanced analysis'});
  await advanced.click();
  await page.getByRole('checkbox', {name: 'Assemble linked evidence'}).check();
  await advanced.click();
  await releaseAssembly();
  await checkCleared();
  await expect(page.getByTestId('reading-config')).toContainText('Linked evidence on');
  checks.push('changing assembly discards the old response');

  const releaseDocument = await delayRealResult();
  await openDocument(page, 'B');
  await releaseDocument();
  await checkCleared();
  await expect(question).toHaveValue('');
  checks.push('changing paper discards the old response and question');
  console.log(checks.join('\n'));
} finally {
  await browser.close();
  await write(resolve(out, 'request-ordering.json'), {checks, requests: queries});
}
