import { expect, test } from '@playwright/test';
import { backend } from './backend';

test.use({ contextOptions: { reducedMotion: 'reduce' } });

test('shows partial UTF-8 content before EOF and reports a truncated stream', async ({ page }) => {
  await backend(page, { default: [{ source: 'a.pdf', chunks: 1 }] });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('1 Band');
  // Model the browser's byte stream: split a multibyte character between reads,
  // coalesce the next two events, then leave the connection open until asserted.
  await page.evaluate(() => {
    const bytes = new TextEncoder().encode('{"type":"content","data":"Grün"}\n{"type":"content","data":"!"}\n');
    const split = bytes.indexOf(0xc3) + 1;
    window.fetch = async () => new Response(new ReadableStream({ start(controller) {
      controller.enqueue(bytes.slice(0, split));
      setTimeout(() => controller.enqueue(bytes.slice(split)), 10);
      window.addEventListener('test-eof', () => controller.close(), { once: true });
    } }));
  });
  await page.getByLabel('Deine Frage').fill('Farbe?');
  await page.keyboard.press('Enter');
  await expect(page.getByText('Grün!', { exact: true })).toBeVisible();
  await expect(page.locator('.answer')).toHaveAttribute('aria-busy', 'true');
  await page.evaluate(() => window.dispatchEvent(new Event('test-eof')));
  await expect(page.getByRole('alert')).toContainText('unterbrochen');
  await expect(page.getByRole('button', { name: 'Noch einmal fragen' })).toBeEnabled();
});

test('reports a backend error and keeps the question', async ({ page }) => {
  await backend(page, { default: [{ source: 'a.pdf', chunks: 1 }] });
  await page.route('**/api/rag/stream', route => route.fulfill({ status: 500, json: { detail: 'Modell nicht erreichbar.' } }));
  await page.goto('/');
  await page.getByLabel('Deine Frage').fill('Farbe?');
  await page.getByRole('button', { name: 'Fragen', exact: true }).click();
  await expect(page.getByRole('status')).toHaveText('Modell nicht erreichbar.');
  await expect(page.getByLabel('Deine Frage')).toHaveValue('Farbe?');
});
