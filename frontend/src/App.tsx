import { createSignal, For, Show } from 'solid-js';
import { render } from '@solidjs/web';
import { Conversation, example, type Turn } from './Conversation';
import { chat, upload, type Message, type Source } from './api';
import './style.css';


const explain = (err: unknown) => err instanceof Error ? err.message : 'Unbekannter Fehler';

function App() {
  const [collection, setCollection] = createSignal('default');
  const [histories, setHistories] = createSignal(new Map<string, Turn[]>());
  const turns = () => histories().get(collection().trim()) ?? [];
  const [prompt, setPrompt] = createSignal('');
  const [busy, setBusy] = createSignal(false);
  const [status, setStatus] = createSignal('');
  const [notice, setNotice] = createSignal('');
  const [ending, setEnding] = createSignal('.pdf');
  let picker!: HTMLInputElement;
  let drawer!: HTMLDialogElement;
  const [source, setSource] = createSignal<Source>();
  const [demo, setDemo] = createSignal(true);
  function openSource(s: Source) { setSource(s); drawer.showModal(); }

  async function ask(e: SubmitEvent) {
    e.preventDefault();
    const key = collection().trim(), question = prompt().trim();
    if (busy() || !key || !question) return;
    const previous = turns();
    const messages: Message[] = previous.filter(t => t.complete).flatMap(t => [
      { role: 'user', content: t.question }, { role: 'assistant', content: t.answer },
    ]);
    messages.push({ role: 'user', content: question });
    let turn: Turn = { question, answer: '', sources: [], complete: false };
    function update(patch: Partial<Turn>) {
      turn = { ...turn, ...patch };
      const next = [...previous, turn];
      setHistories(old => new Map(old).set(key, next));
    }
    update({}); setBusy(true); setPrompt(''); setStatus('Frage wird gesendet …');
    try {
      let finished = false;
      for await (const event of chat(key, messages)) {
        if (event.type === 'content') update({ answer: turn.answer + event.data });
        if (event.type === 'citation') update({ sources: event.data });
        if (event.type === 'status') { setStatus(event.data); finished = event.data === 'Done.'; }
      }
      if (!finished) throw new Error('Die Antwort wurde unterbrochen.');
      update({ complete: true });
    } catch (err) { update({ error: explain(err) }); }
    finally { setBusy(false); setStatus(''); }
  }

  async function embed(e: SubmitEvent) {
    e.preventDefault();
    const files = Array.from(picker.files ?? []), key = collection().trim();
    if (busy() || !key || !files.length) return;
    if (files.some(f => !f.name.toLowerCase().endsWith(ending()))) {
      setNotice(`Bitte nur ${ending()}-Dateien auswählen.`); return;
    }
    setBusy(true); setNotice('Dokumente werden eingebettet …');
    try { await upload(key, ending(), files); picker.value = ''; setNotice(`${files.length} Datei(en) eingebettet in ${key}.`); }
    catch (err) { setNotice(explain(err)); }
    finally { setBusy(false); }
  }

  return <div data-theme="autumn" class="desk"><header class="mast"><span class="mark" aria-hidden="true">✳</span> Lesesaal <span class="mast-note">Research Assistant</span></header>
    <main class="workspace"><aside class="shelf"><small>BIBLIOTHEK / 01</small><h2>Dein Bestand</h2>
      <label>Collection<input class="input" value={collection()} disabled={busy()} onInput={e => { setDemo(false); setCollection(e.currentTarget.value); setNotice(''); setPrompt(''); }} /></label>
      <form onSubmit={embed}><h3>Dokumente hinzufügen</h3><label>Dateityp<select class="select" disabled={busy()} onChange={e => { setEnding(e.currentTarget.value); picker.value = ''; }}><option>.pdf</option><option>.txt</option></select></label>
        <label>Dateien<input class="file-input" type="file" multiple required disabled={busy()} accept={ending()} ref={el => { picker = el; }} /></label>
        <button class="btn upload" disabled={busy() || !collection().trim()}>Hochladen & einbetten</button><p role="status">{notice()}</p>
      </form></aside>
      <section class="reader"><div class="folio"><small>RECHERCHE / 02</small><span class="badge badge-outline">{collection().trim() || 'Keine Collection'}</span></div>
        <h1>Im Gespräch.</h1><p class="intro">Frag nach, lies weiter und prüfe die Quellen.</p>
        <Show when={!turns().length}><div class="sample-bar"><span>{demo() ? 'Fiktives Lesebeispiel · ohne Backend' : 'Noch keine Nachrichten.'}</span><button class="btn btn-ghost btn-xs" onClick={() => setDemo(!demo())}>{demo() ? 'Beispiel ausblenden' : 'Beispiel ansehen'}</button></div>
          <Show when={demo()}><Conversation turn={example} demo open={openSource} /></Show></Show>
        <For each={turns()} keyed={false}>{t => <Conversation turn={t()} open={openSource} />}</For>
        <div class="composer"><p role="status">{status()}</p><form onSubmit={ask}><label class="sr-only" for="question">Deine Frage</label><input id="question" placeholder="Was möchtest du wissen?" required value={prompt()} onInput={e => setPrompt(e.currentTarget.value)} />
          <button class="btn send" disabled={busy() || !collection().trim() || !prompt().trim()}>Frage senden</button></form></div>
      </section></main>
    <dialog class="modal source-panel" aria-labelledby="source-title" ref={el => { drawer = el; }}><div class="modal-box"><small>RANDNOTIZ / QUELLE</small><h2 id="source-title">{source()?.label}</h2><blockquote>{source()?.text}</blockquote><form method="dialog"><button class="btn btn-outline">Schließen</button></form></div><form method="dialog" class="modal-backdrop"><button aria-label="Quellenansicht schließen">Schließen</button></form></dialog>
  </div>;
}
render(() => <App />, document.getElementById('app')!);
