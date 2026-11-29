import { For, Show } from 'solid-js';
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import type { Source } from './api';

export type Turn = { question: string; answer: string; sources: Source[]; complete: boolean; error?: string };
export const example: Turn = {
  question: 'Warum wurden auf dem Bibliotheksdach Wildblumen gepflanzt?',
  answer: 'Das Dach soll **Wildbienen und Schmetterlingen Nahrung bieten**. Deshalb hat das Team Pflanzen mit unterschiedlichen Blütezeiten ausgewählt.\n\nSo bleibt die Fläche nicht nur im Frühjahr attraktiv: Auch im Spätsommer finden Insekten dort noch Nektar.',
  sources: [{ label: 'Dachgarten · Projektnotiz, S. 2', text: 'Auf dem Dach der Stadtteilbibliothek entsteht eine Wildblumenfläche. Früh und spät blühende Arten ergänzen einander, damit Wildbienen und Schmetterlinge über mehrere Jahreszeiten Nahrung finden.' }],
  complete: true,
};

export function Conversation(props: { turn: Turn; demo?: boolean; open: (source: Source) => void }) {
  return <article class="exchange">
    <div class="chat chat-end"><div class="chat-header">Du</div><p class="chat-bubble question">{props.turn.question}</p></div>
    <div class="chat chat-start"><div class="chat-header"><span class="seal" aria-hidden="true">✳</span> Lesesaal {props.demo && <span class="badge badge-sm badge-outline">Beispielchat</span>}</div>
      <div class="chat-bubble response"><div class="answer" innerHTML={DOMPurify.sanitize(marked.parse(props.turn.answer, { async: false }))} />
        <Show when={!props.turn.answer && !props.turn.complete && !props.turn.error}><span class="loading loading-dots loading-sm" aria-label="Antwort wird erstellt" /></Show>
        <Show when={props.turn.error}><p role="alert" class="alert alert-error">{props.turn.error}</p></Show>
        <Show when={props.turn.sources.length}><div class="references"><small>QUELLEN ZUR ANTWORT</small><div class="chips"><For each={props.turn.sources}>{(s, i) => <button type="button" class="btn btn-xs btn-outline" onClick={() => props.open(s)}>[{i() + 1}] {s.label}</button>}</For></div></div></Show>
      </div></div>
  </article>;
}
