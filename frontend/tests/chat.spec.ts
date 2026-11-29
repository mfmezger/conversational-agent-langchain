import { expect, test } from '@playwright/test';

test('upload, follow-up with history, sources and collection isolation', async ({ page }) => {
  await page.route('**/api/embeddings/documents?*', async route => {
    expect(new URL(route.request().url()).searchParams.get('collection_name')).toBe('papers');
    expect(route.request().postData()).toContain('filename="paper.pdf"');
    await route.fulfill({ json: { status: 'success', files: ['paper.pdf'] } });
  });
  const requests: unknown[] = [];
  await page.route('**/api/rag/stream', async route => {
    requests.push(route.request().postDataJSON());
    await route.fulfill({ contentType: 'application/x-ndjson', body: [
      { type: 'status', data: 'Searching documents...' }, { type: 'content', data: '**Grün**' },
      { type: 'citation', data: [{ document: ['Beleg'], metadata: [{ source: 'paper.pdf', page: 3 }] }] },
      { type: 'status', data: 'Done.' },
    ].map(x => JSON.stringify(x)).join('\n') });
  });
  await page.goto('/');
  await page.getByLabel('Collection').fill('papers');
  await page.getByLabel('Dateien').setInputFiles({ name: 'paper.pdf', mimeType: 'application/pdf', buffer: Buffer.from('fixture') });
  await page.getByText('Hochladen & einbetten').click();
  await expect(page.getByText('1 Datei(en) eingebettet in papers.')).toBeVisible();
  for (const prompt of ['Farbe?', 'Welche Seite?']) {
    await page.getByLabel('Deine Frage').fill(prompt);
    await page.getByText('Frage senden').click();
    const article = page.locator('article').filter({ hasText: prompt });
    await expect(article.locator('strong').first()).toHaveText('Grün');
    await article.getByRole('button', { name: /paper.pdf/ }).click();
    await expect(page.getByRole('dialog')).toContainText('Beleg');
    await page.getByRole('dialog').getByRole('button', { name: 'Schließen', exact: true }).click();
  }
  expect(requests[1]).toEqual({ collection_name: 'papers', messages: [
    { role: 'user', content: 'Farbe?' }, { role: 'assistant', content: '**Grün**' }, { role: 'user', content: 'Welche Seite?' },
  ] });
  await page.getByLabel('Collection').fill('other');
  await expect(page.locator('article')).toHaveCount(0);
  await page.getByLabel('Collection').fill('papers');
  await expect(page.getByRole('button', { name: /paper.pdf/ })).toHaveCount(2);
});
