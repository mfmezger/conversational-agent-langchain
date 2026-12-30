import { expect, test, type Page } from '@playwright/test';
import { backend, citation, line } from './backend';

test.use({ contextOptions: { reducedMotion: 'reduce' } });

const passage = { source: 'garten.pdf', page: 0, text: 'Das Dach ist flach.' };
const file = (name: string) => ({ name, mimeType: 'text/plain', buffer: Buffer.from('Text') });
const answer = (content: string, passages = [passage]) => ({ contentType: 'application/x-ndjson', body: citation(passages) + line('content', content) + line('status', 'Done.') });
const question = (page: Page) => page.getByLabel('Deine Frage');
const gate = () => { let open!: () => void; const opened = new Promise<void>(r => { open = r; }); return { open, opened }; };

test('a switch blocks questions and uploads until the new shelf is there, and the last choice wins', async ({ page }) => {
  await backend(page, { default: [{ source: 'a.pdf', chunks: 1 }], langsam: [{ source: 'l1.pdf', chunks: 1 }, { source: 'l2.pdf', chunks: 1 }], ziel: [] });
  const slow = gate();
  await page.route('**/api/collection/langsam/documents', async route => { await slow.opened; await route.fallback(); });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('1 Band');
  await page.getByLabel('Sammlung').selectOption('langsam');
  await question(page).fill('Was?');
  await expect(page.getByRole('button', { name: 'Fragen', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Buch dazustellen' })).toBeDisabled();

  await page.getByLabel('Sammlung').selectOption('ziel');
  await expect(page.locator('.plate')).toHaveText('0 Bände');
  const late = page.waitForResponse('**/api/collection/langsam/documents');
  slow.open(); await late;
  await page.waitForTimeout(100);
  await expect(page.locator('.plate')).toHaveText('0 Bände');
  await expect(page.getByLabel('Sammlung')).toHaveValue('ziel');
  await page.route('**/api/rag/stream', route => { expect(route.request().postDataJSON().collection_name).toBe('ziel'); return route.fulfill(answer('Ja [0].')); });
  await page.keyboard.press('Enter');
  await question(page).fill('Was?'); await page.keyboard.press('Enter');
  await expect(page.locator('.answer')).toContainText('Ja.');
});

test('retries a collection that could not be loaded', async ({ page }) => {
  await backend(page, { default: [{ source: 'a.pdf', chunks: 1 }], ziel: [] });
  let broken = true;
  await page.route('**/api/collection/ziel/documents', route => broken ? route.fulfill({ status: 500, json: { detail: 'Kaputt.' } }) : route.fallback());
  await page.goto('/');
  await page.getByLabel('Sammlung').selectOption('ziel');
  await expect(page.getByRole('status')).toContainText('Kaputt.');
  broken = false;
  await expect(page.locator('.plate')).toHaveText('0 Bände', { timeout: 8000 });
});

test('a failed follow-up keeps the conversation for the next try', async ({ page }) => {
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 1 }] });
  const sent: { role: string; content: string }[][] = [];
  await page.route('**/api/rag/stream', route => {
    sent.push(route.request().postDataJSON().messages);
    return route.fulfill(sent.length === 2 ? { status: 500, json: { detail: 'Modell weg.' } } : answer('Flach [0].'));
  });
  await page.goto('/');
  await question(page).fill('Wie ist das Dach?'); await page.keyboard.press('Enter');
  await expect(page.locator('.answer')).toContainText('Flach.');
  await question(page).fill('Und die Decke?'); await page.keyboard.press('Enter');
  await expect(page.getByRole('status')).toHaveText('Modell weg.');
  await question(page).press('Enter');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Und die Decke?');
  expect(sent[2]).toEqual([{ role: 'user', content: 'Wie ist das Dach?' }, { role: 'assistant', content: 'Flach.' }, { role: 'user', content: 'Und die Decke?' }]);
});

test('shows what arrived when only half of an upload fails', async ({ page }) => {
  const shelf = { default: [] as { source: string; chunks: number }[] };
  await backend(page, shelf);
  await page.route('**/api/embeddings/documents?*', route => {
    if (route.request().url().includes('.pdf')) return route.fulfill({ status: 500, json: { detail: 'PDF kaputt.' } });
    shelf.default.push({ source: 'neu.txt', chunks: 1 });
    return route.fulfill({ json: { status: 'success', files: ['neu.txt'] } });
  });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('0 Bände');
  // Ein echter Klick: Nichts darf über dem Knopf liegen.
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Buch dazustellen' }).click();
  await (await chooser).setFiles([file('neu.txt'), file('alt.pdf')]);
  await expect(page.locator('.plate')).toHaveText('1 Band');
  await expect(page.getByRole('status')).toHaveText('PDF kaputt. 1 Buch steht trotzdem im Regal.');
});

test('ties citations to the right sentence and loads nothing from outside', async ({ page }) => {
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 1 }] });
  const outside: string[] = [];
  page.on('request', r => { if (r.url().includes('example.com')) outside.push(r.url()); });
  await page.route('**/api/rag/stream', route => route.fulfill(answer([
    '**Das Dach ist flach [0]. Die Farbe ist blau.** Danach kommt nichts.',
    '„Es ist wirklich flach.“ [0] Die Wand ist rot.',
    '> Das Dach ist sehr flach [0].',
    'Es bleibt flach [0]. 2026 kommt ein Umbau.',
    '<b>Es bleibt so [0].</b> Die Tür ist grün.',
    '**Es ist flach [0]**. 2027 kommt eine Tür.',
    '<b>Es ist flach [0]</b>. 2028 kommt ein Fenster.',
    '<b>Es ist so.</b> [0] Der Boden ist grau.',
    '<b>Es ist so [0]!</b> Der Keller ist nass.',
    'Der Plan gilt [0]. 2029? Das ist offen.',
    'Es ist so [0].<br>Das Tor ist zu.',
    '![x](https://example.com/a.png?q=geheim) <img src="https://example.com/b.png"> <b style="background:url(https://example.com/c.png)">Text</b> [0].',
  ].join('\n\n'))));
  await page.goto('/');
  await question(page).fill('Wie?'); await page.keyboard.press('Enter');
  await expect(page.locator('.sentence.loose')).toHaveText(['Die Farbe ist blau.', 'Danach kommt nichts.', 'Die Wand ist rot.', '2026 kommt ein Umbau.', 'Die Tür ist grün.', '2027 kommt eine Tür.', '2028 kommt ein Fenster.', 'Der Boden ist grau.', 'Der Keller ist nass.', '2029?', 'Das ist offen.', 'Das Tor ist zu.']);
  await expect(page.locator('.answer strong')).toHaveText(['Das Dach ist flach.', 'Die Farbe ist blau.', 'Es ist flach']);
  await expect(page.locator('.answer')).not.toContainText(/[*[]/);
  await expect(page.locator('.answer img, .answer [style]')).toHaveCount(0);
  expect(outside).toEqual([]);
});

test('lists the documents when the shelf cannot be drawn', async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...rest: unknown[]) {
      return type === 'webgl2' ? null : (original as (...a: unknown[]) => unknown).call(this, type, ...rest);
    } as typeof original;
  });
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 1 }] });
  await page.route('**/documents/content?*', route => route.fulfill({ json: { source: 'garten.pdf', pages: [{ page: 0, text: 'Vorwort.' }] } }));
  await page.goto('/');
  await page.getByRole('button', { name: 'garten' }).click();
  await expect(page.getByRole('dialog')).toContainText('Vorwort.');
});

test('lists the documents when they do not all fit', async ({ page }) => {
  await backend(page, { default: Array.from({ length: 900 }, (_, i) => ({ source: `band-${i}.pdf`, chunks: 90 })) });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('900 Bände');
  await expect(page.getByRole('navigation', { name: 'Bestand' })).toHaveClass('stock some');
});

test('a slow book does not replace the one opened after it', async ({ page }) => {
  await backend(page, { default: [{ source: 'eins.pdf', chunks: 1 }, { source: 'zwei.pdf', chunks: 1 }] });
  const slow = gate();
  await page.route('**/documents/content?*', async route => {
    const source = new URL(route.request().url()).searchParams.get('source')!;
    if (source === 'eins.pdf') await slow.opened;
    await route.fulfill({ json: { source, pages: [{ page: 0, text: `Inhalt ${source}` }] } });
  });
  await page.goto('/');
  await expect(page.locator('.plate')).toHaveText('2 Bände');
  for (const name of ['eins', 'zwei']) { await page.getByRole('button', { name }).focus(); await page.keyboard.press('Enter'); }
  await expect(page.getByRole('dialog')).toContainText('Inhalt zwei.pdf');
  const late = page.waitForResponse(r => r.url().includes('eins.pdf'));
  slow.open(); await late;
  await page.waitForTimeout(100);
  await expect(page.getByRole('dialog')).toContainText('Inhalt zwei.pdf');
});

test('highlights the cited occurrence when a text repeats on the page', async ({ page }) => {
  await backend(page, { default: [{ source: 'garten.pdf', chunks: 1 }] });
  const text = `🌿 Vorwort. ${passage.text} Nachtrag. ${passage.text}`;
  // Das Backend zählt Zeichen, JavaScript zählt für das Blatt zwei.
  const start = [...text.slice(0, text.lastIndexOf(passage.text))].length;
  await page.route('**/api/rag/stream', route => route.fulfill({ contentType: 'application/x-ndjson',
    body: line('citation', [{ document: [passage.text], metadata: [{ source: 'garten.pdf', page: 0, start_index: start }] }]) + line('content', 'Ja [0].') + line('status', 'Done.') }));
  await page.route('**/documents/content?*', route => route.fulfill({ json: { source: 'garten.pdf', pages: [{ page: 0, text }] } }));
  await page.goto('/');
  await question(page).fill('Wie?'); await page.keyboard.press('Enter');
  await page.locator('.sheet').click();
  await expect(page.locator('.leaf-body .passage')).toHaveText(passage.text);
  await expect(page.locator('.leaf-body > span').first()).toContainText('Nachtrag.');
});

test('asks nothing without a collection and says when nothing was found', async ({ page }) => {
  const shelf: Record<string, { source: string; chunks: number }[]> = {};
  await backend(page, shelf);
  await page.goto('/');
  await expect(page.getByRole('status')).toHaveText('Es gibt noch keine Sammlung.');
  await question(page).fill('Wie?');
  await expect(page.getByRole('button', { name: 'Fragen', exact: true })).toBeDisabled();
  await expect(page.getByRole('status')).toHaveText('Es gibt noch keine Sammlung.');

  shelf.default = [];
  await page.route('**/api/rag/stream', route => route.fulfill(answer('Das weiß ich nicht.', [])));
  await page.reload();
  await expect(page.locator('.plate')).toHaveText('0 Bände');
  await question(page).fill('Wie?'); await page.keyboard.press('Enter');
  await expect(page.getByText('Dazu steht nichts im Regal.')).toBeVisible();
});
