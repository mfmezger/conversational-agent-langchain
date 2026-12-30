import type { Page } from '@playwright/test';

type Doc = { source: string; page?: number; text: string };
export const line = (type: string, data: unknown) => JSON.stringify({ type, data }) + '\n';
export const citation = (docs: Doc[]) => line('citation', docs.map(({ text, ...metadata }) => ({ document: [text], metadata: [metadata] })));

/** Spielt das Backend nach. `shelf` lässt sich im Test verändern. */
export async function backend(page: Page, shelf: Record<string, { source: string; chunks: number }[]>) {
  await page.route('**/api/collection/', route => route.fulfill({ json: Object.keys(shelf) }));
  await page.route('**/api/collection/*/documents', route => {
    const name = decodeURIComponent(new URL(route.request().url()).pathname.split('/')[3]);
    return route.fulfill({ json: shelf[name] });
  });
}
