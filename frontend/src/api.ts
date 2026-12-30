export type Message = { role: 'user' | 'assistant'; content: string };
/** Eine Fundstelle. `page` zählt ab 0, Textdateien haben keine Seiten. `start` ist die Position auf der Seite in Unicode-Zeichen, ältere Bestände kennen sie nicht. */
export type Passage = { source: string; page?: number; start?: number; text: string };
export type Volume = { source: string; chunks: number };
export type Leaf = { page: number | null; text: string };
type Event = { type: 'content' | 'status'; data: string } | { type: 'citation'; data: Passage[] };

/** Dateiname ohne Endung, lesbar für Buchrücken und Überschriften. */
export const titleOf = (source: string) => source.replace(/\.(pdf|txt)$/i, '').replace(/[_-]+/g, ' ').trim() || source;

function parseEvent(line: string): Event {
  const { type, data } = JSON.parse(line);
  if ((type === 'status' || type === 'content') && typeof data === 'string') return { type, data };
  if (type === 'citation' && Array.isArray(data)) return { type, data: data.map(({ document, metadata }) => {
    const meta = metadata?.[0] ?? {};
    return { source: meta.source ?? 'Dokument', page: meta.page ?? undefined, start: meta.start_index ?? undefined, text: document.join('\n') };
  }) };
  throw new Error('Unerwartetes Stream-Format.');
}

async function request(path: string, init?: RequestInit) {
  const response = await fetch(`/api/${path}`, init).catch(err => {
    if (init?.signal?.aborted) throw err;
    throw new Error('Das Backend antwortet nicht.');
  });
  if (!response.ok) {
    if (response.status === 409) throw new Error('Ein Buch mit diesem Namen steht schon im Regal.');
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string' ? error.detail : `Backend-Fehler (HTTP ${response.status})`);
  }
  return response;
}
const json = async <T,>(path: string): Promise<T> => (await request(path)).json();
const documents = (collection: string) => `collection/${encodeURIComponent(collection)}/documents`;

export const listCollections = () => json<string[]>('collection/');
export const listVolumes = (collection: string) => json<Volume[]>(documents(collection));
export const readVolume = async (collection: string, source: string) =>
  (await json<{ pages: Leaf[] }>(`${documents(collection)}/content?${new URLSearchParams({ source })}`)).pages;

/** Reihenfolge der Fundstellen = Nummern in der Antwort, beginnend bei 0. */
export async function* chat(collection_name: string, messages: Message[], signal: AbortSignal) {
  const response = await request('rag/stream', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ collection_name, messages }), signal,
  });
  if (!response.body) throw new Error('Keine Antwort vom Backend.');
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      const lines = (pending + (value ?? '')).split('\n');
      pending = lines.pop()!;
      for (const line of lines) if (line.trim()) yield parseEvent(line);
      if (done) break;
    }
    if (pending.trim()) yield parseEvent(pending);
  } finally { await reader.cancel().catch(() => undefined); }
}

export async function upload(collection_name: string, file_ending: string, files: File[]) {
  const form = new FormData();
  for (const file of files) form.append('files', file);
  await request(`embeddings/documents?${new URLSearchParams({ collection_name, file_ending })}`, { method: 'POST', body: form });
}
