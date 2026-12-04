import { expect } from '@playwright/test';

export async function revealEvidence(page, total, wait) {
  const cards = page.getByTestId('evidence-result');
  await expect(cards).toHaveCount(Math.min(5, total), wait);
  for (let count = 5; count < total; count += 5) {
    await page.getByRole('button', { name: 'Show more evidence' }).click();
    await expect(cards).toHaveCount(Math.min(count + 5, total), wait);
  }
}
