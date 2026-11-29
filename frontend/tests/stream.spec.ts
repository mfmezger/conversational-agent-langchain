import { test, expect } from '@playwright/test';

test('shows partial UTF-8 content before EOF and reports a truncated stream', async ({ page }) => {
  await page.goto('/');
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
  await page.getByText('Frage senden').click();
  await expect(page.getByText('Grün!', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Collection')).toBeDisabled();
  await page.evaluate(() => window.dispatchEvent(new Event('test-eof')));
  await expect(page.getByRole('alert')).toContainText('unterbrochen');
  await expect(page.getByLabel('Collection')).toBeEnabled();
});
