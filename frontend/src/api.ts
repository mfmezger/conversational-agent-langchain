export type Message = { role: 'user' | 'assistant'; content: string };
export type Source = { text: string; label: string };
type Event = { type: 'content' | 'status'; data: string } | { type: 'citation'; data: Source[] };

function parseEvent(line: string): Event {
  const { type, data } = JSON.parse(line);
  if ((type === 'status' || type === 'content') && typeof data === 'string') return { type, data };
  if (type === 'citation' && Array.isArray(data)) return { type, data: data.map(({ document, metadata }) => {
    const meta = metadata?.[0] ?? {};
    return { text: document.join('\n'), label: [meta.source, meta.page != null && `Seite ${meta.page}`].filter(Boolean).join(' · ') || 'Dokument' };
  }) };
  throw new Error('Unerwartetes Stream-Format.');
}

async function checked(response: Response) {
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string' ? error.detail : `Backend-Fehler (HTTP ${response.status})`);
  }
  return response;
}

export async function* chat(collection_name: string, messages: Message[]) {
  const response = await checked(await fetch('/api/rag/stream', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ collection_name, messages }),
  }));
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
  } finally { await reader.cancel(); }
}

export async function upload(collection_name: string, file_ending: string, files: File[]) {
  const form = new FormData();
  for (const file of files) form.append('files', file);
  await checked(await fetch(`/api/embeddings/documents?${new URLSearchParams({ collection_name, file_ending })}`, { method: 'POST', body: form }));
}
