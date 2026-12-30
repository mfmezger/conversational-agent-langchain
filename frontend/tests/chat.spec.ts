import { expect, test } from '@playwright/test';
import { backend, citation, line } from './backend';

test.use({ contextOptions: { reducedMotion: 'reduce' } });

const passages = [
  { source: 'garten.pdf', page: 0, text: 'Das Dach ist flach. Dort wachsen seit 2019 heimische Wildblumen für Bienen.' },
  { source: 'statik.pdf', page: 4, text: 'Die Decke trägt 120 kg.' },
];

test('answers with sources, opens a source and keeps the history', async ({ page }) => {
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 9 }, { source: 'statik.pdf', chunks: 3 }] });
  await page.route('**/api/collection/default/documents/content?*', route => {
    expect(new URL(route.request().url()).searchParams.get('source')).toBe('garten.pdf');
    return route.fulfill({ json: { source: 'garten.pdf', pages: [{ page: 0, text: `Vorwort. ${passages[0].text} Ende.` }, { page: 1, text: 'Zweite Seite' }, { page: 2, text: 'Dritte Seite' }] } });
  });
  const requests: { messages: unknown[] }[] = [];
  await page.route('**/api/rag/stream', route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ contentType: 'application/x-ndjson', body: [
      line('status', 'Searching documents...'), citation(passages),
      line('content', '- Auf dem Dach wachsen **Wildblumen** für Bienen. [0]\n- Vermutlich sieht das schön aus.\n- Es trägt 120 kg [1].'),
      citation(passages), line('status', 'Done.'),
    ].join('') });
  });
  await page.goto('/');
  await page.getByLabel('Deine Frage').fill('Was wächst dort?');
  await page.getByRole('button', { name: 'Fragen', exact: true }).click();

  const answer = page.locator('.answer');
  await expect(answer.locator('strong')).toHaveText('Wildblumen');
  await expect(answer).not.toContainText('[');
  await expect(answer.locator('.loose')).toHaveText('Vermutlich sieht das schön aus.');
  // Das Backend zählt Quellen ab 0.
  const garten = page.locator('.sheet', { hasText: 'garten' }), statik = page.locator('.sheet', { hasText: 'statik' });
  await expect(garten.locator('mark')).toContainText('Wildblumen für Bienen');
  await answer.getByText('Es trägt 120 kg').click();
  await expect(statik).toHaveClass(/\bon\b/);
  await expect(garten).not.toHaveClass(/\bon\b/);
  await expect(statik).toContainText('Seite 5');

  await answer.getByText('Auf dem Dach').click();
  await garten.click();
  const book = page.getByRole('dialog');
  await expect(book).toContainText('Vorwort.');
  await expect(book.locator('mark')).toContainText('Wildblumen für Bienen');
  await expect(book).toContainText('Zweite Seite');
  await book.getByRole('button', { name: 'Weiterblättern' }).click();
  await expect(book).toContainText('Dritte Seite');
  await page.keyboard.press('Escape');
  await expect(book).toBeHidden();

  await page.getByLabel('Deine Frage').fill('Und die Decke?');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Und die Decke?');
  expect(requests[1].messages).toHaveLength(3);
  // Alte Nummern würden auf die Quellen der neuen Antwort zeigen.
  expect(JSON.stringify(requests[1].messages)).not.toMatch(/\[\d/);
  expect(requests[1].messages[2]).toEqual({ role: 'user', content: 'Und die Decke?' });

  // Eine frühere Frage liegt mit Antwort und Quellen wieder auf dem Tisch.
  await page.getByRole('button', { name: 'Was wächst dort?' }).click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Was wächst dort?');
  await expect(garten).toBeVisible();
});

test('keeps sentences with abbreviations and dates together', async ({ page }) => {
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 9 }] });
  await page.route('**/api/rag/stream', route => route.fulfill({ contentType: 'application/x-ndjson', body: [
    citation(passages), line('content', '**Kurz:** Das Dach bzw. Die Decke wurde am 14. März geprüft [0, 1]. Danach z. B. Die Wand. [7]'), line('status', 'Done.'),
  ].join('') }));
  await page.goto('/');
  await page.getByLabel('Deine Frage').fill('Wann?');
  await page.getByRole('button', { name: 'Fragen', exact: true }).click();
  await expect(page.locator('.sentence')).toHaveText(['Kurz: Das Dach bzw. Die Decke wurde am 14. März geprüft.', 'Danach z. B. Die Wand.']);
  // Quelle 7 gibt es nicht, der Satz gilt deshalb als unbelegt.
  await expect(page.locator('.sentence.loose')).toHaveText('Danach z. B. Die Wand.');
  await expect(page.locator('.sheet.on')).toHaveCount(2);
});

test('uploads by file type and shelves the new book', async ({ page }) => {
  const shelf = { default: [{ source: 'alt.pdf', chunks: 1 }], papers: [] as { source: string; chunks: number }[] };
  await backend(page, shelf);
  await page.route('**/api/embeddings/documents?*', async route => {
    const query = new URL(route.request().url()).searchParams;
    expect(query.get('collection_name')).toBe('papers');
    expect(query.get('file_ending')).toBe('.txt');
    expect(route.request().postData()).toContain('filename="neu.TXT"');
    shelf.papers.push({ source: 'neu.TXT', chunks: 2 });
    await route.fulfill({ json: { status: 'success', files: ['neu.TXT'] } });
  });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('1 Band');
  await page.getByLabel('Sammlung').selectOption('papers');
  await expect(page.getByText('Das Regal ist noch leer.')).toBeVisible();
  const file = (name: string) => ({ name, mimeType: 'text/plain', buffer: Buffer.from('Text') });
  await page.getByLabel('Dateien').setInputFiles(file('bild.png'));
  await expect(page.getByRole('status')).toContainText('nur .pdf und .txt');
  await page.getByLabel('Dateien').setInputFiles(file('neu.TXT'));
  await expect(page.locator('.plate')).toHaveText('1 Band');
  await page.getByLabel('Dateien').setInputFiles(file('neu.TXT'));
  await expect(page.getByRole('status')).toContainText('»neu« steht schon im Regal');
  await page.unroute('**/api/embeddings/documents?*');
  await page.route('**/api/embeddings/documents?*', route => route.fulfill({ status: 409, json: { detail: 'Already in the collection' } }));
  await page.getByLabel('Dateien').setInputFiles(file('fremd.txt'));
  await expect(page.getByRole('status')).toContainText('Ein Buch mit diesem Namen steht schon im Regal');
});
