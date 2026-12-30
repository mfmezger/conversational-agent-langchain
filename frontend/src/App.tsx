import { createMemo, createSignal, flush, For, onSettled, Show } from 'solid-js';
import { render } from '@solidjs/web';
import '@fontsource/grenze/latin-400.css';
import '@fontsource/grenze/latin-600.css';
import '@fontsource-variable/literata/index.css';
import './style.css';
import { chat, listCollections, listVolumes, readVolume, titleOf, upload, type Message, type Passage, type Volume } from './api';
import { Room, type Book } from './room';
import { evidence, flow, parseAnswer, uncite, type Sentence } from './text';
import { Tome, type Opening } from './Tome';

/** `history` sind die Nachrichten davor. So lässt sich an jede frühere Frage wieder anknüpfen. */
type Turn = { question: string; answer: string; passages: Passage[]; history: Message[]; complete: boolean; error?: string };

const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const wait = (ms: number) => new Promise<void>(r => setTimeout(r, still ? 0 : ms));
const explain = (err: unknown) => err instanceof Error ? err.message : 'Unbekannter Fehler';
const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
const TILT = [-1.6, 1.3, -.6, 1.9, -1.1];
const THREADS = 5;

const remembered = () => { try { return localStorage.getItem('sammlung') ?? 'default'; } catch { return 'default'; } };
const remember = (name: string) => { try { localStorage.setItem('sammlung', name); } catch { /* nur Komfort */ } };

function App() {
  const [phase, setPhase] = createSignal<'idle' | 'search' | 'table'>('idle');
  const [collection, setCollection] = createSignal(remembered());
  const [collections, setCollections] = createSignal<string[]>([]);
  const [volumes, setVolumes] = createSignal<Volume[]>();
  const [turn, setTurn] = createSignal<Turn>();
  const [past, setPast] = createSignal<Turn[]>([]);
  const [active, setActive] = createSignal<number>();
  const [prompt, setPrompt] = createSignal('');
  const [notice, setNotice] = createSignal('');
  const [spine, setSpine] = createSignal('');
  const [writing, setWriting] = createSignal(false);
  const [uploading, setUploading] = createSignal(false);
  const [missing, setMissing] = createSignal<Room['missing']>('none');
  const [dragging, setDragging] = createSignal(false);
  let canvas!: HTMLCanvasElement, edge!: HTMLElement, threads!: SVGSVGElement, picker!: HTMLInputElement;
  let answer: HTMLElement | undefined, room: Room | undefined, openTome!: (o: Opening) => void;
  let abort = new AbortController(), pointed = 0, found: Book[] | undefined;
  // Nur der jeweils letzte Ladevorgang darf etwas ändern.
  let loading = 0, reading = 0;

  const blocks = createMemo(() => { const t = turn(); return t ? parseAnswer(t.answer, t.passages.length) : []; });
  const sentences = createMemo(() => blocks().flatMap(b => b.kind === 'raw' ? [] : b.sentences));
  const current = () => { const i = active(); return i === undefined ? undefined : sentences()[i]; };
  const loose = () => sentences().filter(s => s.loose).length;
  const used = createMemo(() => new Set(sentences().flatMap(s => s.cites)));
  // Beim Schreiben entsteht jeder Satz ständig neu. Als Text verglichen ändern sich die Blätter nur, wenn es nötig ist.
  const focus = createMemo(() => current()?.plain ?? '');
  const cited = createMemo(() => current()?.cites.join() ?? '');
  const lit = (n: number) => cited().split(',').includes(String(n));
  /** Belegen mehrere Blätter einen Satz, rutschen sie nebeneinander, statt sich zu verdecken. */
  function slot(n: number) {
    const together = cited().split(',').map(Number), k = together.length > 1 ? together.indexOf(n) : -1, at = k < 0 ? n : k;
    const last = Math.ceil(turn()!.passages.length / 2) - 1;
    return { row: k < 0 ? Math.floor(n / 2) : [0, last, last / 2][Math.floor(k / 2)], col: at % 2, solo: k < 0 && n % 2 === 0 && n === turn()!.passages.length - 1 };
  }

  // --- Raum ---------------------------------------------------------------

  function frame(time: number) {
    if (!room) return;
    edge.style.transform = `translateY(${room.desk}px)`;
    setMissing(room.missing);
    if (still) { drawThreads(); return; }
    if (phase() === 'idle' && time - pointed > 4) {
      // Niemand da: Die Lampe wandert langsam allein am Regal entlang.
      room.target = { x: innerWidth * (.5 + .36 * Math.sin(time * .23)), y: room.shelf * (.55 + .27 * Math.sin(time * .37)) };
    } else if (phase() === 'search') {
      if (!found) room.target = { x: innerWidth * (.5 + .4 * Math.sin(time * 2.1)), y: room.shelf * (.52 + .3 * Math.sin(time * .9)) };
      else if (found.length && !visiting) room.aim(found[Math.floor(time / 1.4) % found.length]);
    }
    drawThreads();
  }

  function drawThreads() {
    const s = current(), groups = threads.querySelectorAll('g');
    const from = s && phase() === 'table' ? answer?.querySelector(`[data-s="${s.i}"]`)?.getBoundingClientRect() : undefined;
    const col = answer?.getBoundingClientRect();
    groups.forEach((g, k) => {
      const sheet = from && s!.cites[k] !== undefined ? document.querySelector(`[data-p="${s!.cites[k]}"]`) : undefined;
      const to = sheet && (sheet.querySelector('mark') ?? sheet).getBoundingClientRect(), box = sheet?.getBoundingClientRect();
      g.style.opacity = to ? '1' : '0';
      if (!to || !box || !from || !col) return;
      if (k === 0) room!.target = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
      const beside = box.x > col.right, y1 = from.y + from.height / 2;
      const y2 = Math.min(Math.max(to.y + Math.min(to.height, box.height) / 2, box.y + 20), box.bottom - 20);
      const x1 = beside ? col.right + 10 : col.right - 2, x2 = beside ? box.x + 16 : box.right - 10;
      const bend = beside ? `${x1 + (x2 - x1) * .55} ${y1} ${x1 + (x2 - x1) * .45} ${y2}` : `${innerWidth + 4} ${y1} ${innerWidth + 4} ${y2}`;
      for (const p of g.querySelectorAll('path')) p.setAttribute('d', `M${x1} ${y1}C${bend} ${x2} ${y2}`);
      const dot = g.querySelector('circle')!; dot.setAttribute('cx', String(x1)); dot.setAttribute('cy', String(y1));
    });
  }

  function select(i: number | undefined) {
    if (i === undefined || active() === i) return;
    setActive(i); flush();
    const first = current()?.cites[0];
    if (first === undefined) return;
    if (!still) for (const p of threads.querySelectorAll('path'))
      p.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 420, easing: 'cubic-bezier(.3,0,.1,1)' });
    for (const n of current()!.cites) {
      const body = document.querySelector<HTMLElement>(`[data-p="${n}"] .excerpt`), mark = body?.querySelector<HTMLElement>('mark');
      body?.scrollTo({ top: mark ? mark.offsetTop - 40 : 0, behavior: still ? 'auto' : 'smooth' });
    }
    if (innerWidth < 820 && !writing()) document.querySelector(`[data-p="${first}"]`)?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: still ? 'auto' : 'smooth' });
  }

  // --- Fragen -------------------------------------------------------------

  let visiting = false;
  /** Das Licht bleibt bei jedem gefundenen Buch kurz stehen. */
  async function visit(passages: Passage[], signal: AbortSignal) {
    if (!room) return;
    const sources = [...new Set(passages.map(p => p.source))];
    room.clear();
    if (sources.some(s => !room!.find(s))) room.fill(volumes() ?? [], sources);
    found = sources.flatMap(s => room!.find(s) ?? []);
    visiting = true;
    for (const b of found) {
      room.aim(b); await wait(300); if (signal.aborted) break;
      room.light(b); await wait(170); if (signal.aborted) break;
    }
    visiting = false;
  }

  /** Aus den Büchern werden Blätter auf dem Tisch. */
  function lay(passages: Passage[]) {
    setPhase('table'); setPrompt(''); flush();
    if (!room) return;
    room.leanTo = 1; room.powerTo = 1; room.target = { x: innerWidth * .62, y: innerHeight * .5 };
    passages.forEach((p, i) => {
      const sheet = document.querySelector<HTMLElement>(`[data-p="${i}"]`), book = room!.find(p.source);
      if (!sheet || !book) return;
      room!.take(book);
      if (still) return;
      const from = room!.rect(book), box = sheet.getBoundingClientRect(), w = sheet.offsetWidth, h = sheet.offsetHeight;
      const dx = from.x - box.x, dy = from.y - box.y, timing = { duration: 980, delay: i * 90, fill: 'backwards' as const };
      const cover = sheet.querySelector<HTMLElement>('.cover')!;
      cover.style.backgroundImage = `url(${room!.spine(book)})`;
      sheet.animate([
        { transform: `translate(${dx}px,${dy}px) scale(${from.w / w},${from.h / h})`, easing: 'cubic-bezier(.3,0,.4,1)' },
        { transform: `translate(${dx * .72}px,${dy * .55 - 24}px) scale(${from.w / w * 1.4},${from.h / h * 1.1})`, offset: .34, easing: 'cubic-bezier(.16,1,.3,1)' },
        { transform: 'none' },
      ], timing);
      cover.animate([{ opacity: 1 }, { opacity: 1, offset: .36 }, { opacity: 0, offset: .52 }, { opacity: 0 }], timing);
    });
  }

  /** Räumt den Tisch und legt die letzte Frage auf den Stapel. */
  function clearTable() {
    abort.abort(); abort = new AbortController(); reading++;
    const previous = turn();
    if (previous?.complete) setPast(p => [previous, ...p.filter(t => t !== previous)]);
    setActive(undefined); setNotice(''); found = undefined; visiting = false; scrollTo({ top: 0 });
    if (room) { room.clear(); room.leanTo = 0; room.powerTo = 1; }
    return { previous, signal: abort.signal };
  }

  async function ask(question: string) {
    const { previous, signal } = clearTable();
    const history: Message[] = previous?.complete
      ? [...previous.history, { role: 'user', content: previous.question }, { role: 'assistant', content: uncite(previous.answer) }]
      : previous?.history ?? [];
    let now: Turn = { question, history, answer: '', passages: [], complete: false }, laid = false, finished = false, looked = false;
    const update = (patch: Partial<Turn>) => { now = { ...now, ...patch }; setTurn(now); };
    update({}); setWriting(true); setPrompt(question); setPhase('search'); setNotice('Das Licht sucht im Regal …');
    if (room) room.powerTo = 1.15;
    try {
      for await (const event of chat(collection(), [...history, { role: 'user', content: question }], signal)) {
        if (signal.aborted) return;
        if (event.type === 'citation' && (!looked || JSON.stringify(event.data) !== JSON.stringify(now.passages))) {
          looked = true; update({ passages: event.data });
          if (!laid) {
            setNotice(event.data.length ? `${count(event.data.length, 'Stelle', 'Stellen')} gefunden, ich lese nach …` : 'Dazu steht nichts im Regal …');
            await visit(event.data, signal);
          }
        }
        if (event.type === 'status') {
          finished = event.data === 'Done.';
          // Nach den ersten Treffern noch eine Suche: Das Backend hat die Frage umformuliert.
          if (event.data === 'Searching documents...' && looked) { looked = false; found = undefined; room?.clear(); setNotice('Das passte nicht. Ich suche mit anderen Worten …'); }
        }
        if (event.type === 'content') {
          update({ answer: now.answer + event.data });
          if (!laid) { laid = true; setNotice(''); lay(now.passages); }
          flush();
          select(sentences().filter(s => s.cites.length).at(-1)?.i);
        }
        if (signal.aborted) return;
      }
      if (!finished) throw new Error('Die Antwort wurde unterbrochen.');
      if (!now.answer.trim()) throw new Error('Es kam keine Antwort zurück.');
      update({ complete: true }); flush();
      select(sentences().find(s => s.cites.length)?.i);
    } catch (err) {
      if (signal.aborted) return;
      if (laid) update({ error: explain(err) });
      // Die letzte Frage bleibt im Hintergrund, damit ein neuer Versuch den Zusammenhang behält.
      else { setTurn(previous); setPhase('idle'); room?.clear(); setNotice(explain(err)); }
    } finally { if (!signal.aborted) setWriting(false); }
  }

  async function reopen(old: Turn) {
    const { signal } = clearTable();
    setWriting(true); setPhase('search'); setPrompt(old.question);
    await wait(350);
    if (signal.aborted) return;
    setTurn(old); setPast(p => p.filter(t => t !== old));
    await visit(old.passages, signal);
    if (signal.aborted) return;
    flush(); lay(old.passages); setWriting(false);
    await wait(900);
    if (!signal.aborted) select(sentences().find(s => s.cites.length)?.i);
  }

  function home() {
    clearTable(); setTurn(undefined); setPhase('idle'); setPrompt(''); setWriting(false);
  }

  // --- Bestand ------------------------------------------------------------

  async function load(name = collection()): Promise<void> {
    const mine = ++loading;
    setCollection(name); setVolumes(undefined); room?.fill([]);
    try {
      const names = await listCollections();
      if (mine !== loading) return;
      const next = names.includes(name) ? name : names.includes('default') ? 'default' : names[0];
      setCollections(names);
      if (!next) { setNotice('Es gibt noch keine Sammlung.'); return; }
      const list = await listVolumes(next);
      if (mine !== loading) return;
      setCollection(next); setVolumes(list); setNotice(''); room?.fill(list);
    } catch (err) {
      if (mine !== loading) return;
      setNotice(`${explain(err)} Ich versuche es gleich noch einmal.`);
      setTimeout(() => { if (mine === loading) void load(name); }, 4000);
    }
  }

  async function add(files: File[]) {
    if (uploading() || !files.length || !collections().length) return;
    const name = collection(), shelf = volumes();
    if (!shelf) { setNotice('Das Regal wird noch eingeräumt. Versuch es gleich noch einmal.'); return; }
    const groups = new Map<string, File[]>();
    for (const f of files) {
      const ending = /\.(pdf|txt)$/i.exec(f.name)?.[0].toLowerCase();
      if (!ending) { setNotice(`»${f.name}« passt nicht ins Regal. Es nimmt nur .pdf und .txt.`); return; }
      groups.set(ending, [...groups.get(ending) ?? [], f]);
    }
    const twice = files.find(f => shelf.some(v => v.source === f.name));
    if (twice) { setNotice(`»${titleOf(twice.name)}« steht schon im Regal.`); return; }
    setUploading(true); setNotice(`${count(files.length, 'Buch wird', 'Bücher werden')} eingebunden …`);
    try {
      // PDFs und Textdateien gehen getrennt hoch. Scheitert eine Hälfte, steht die andere trotzdem im Regal.
      const failed: string[] = [];
      for (const [ending, group] of groups) await upload(name, ending, group).catch(err => { failed.push(explain(err)); });
      const list = await listVolumes(name), names = files.map(f => f.name), arrived = names.filter(n => list.some(v => v.source === n));
      setVolumes(list); room?.fill(list, arrived); shelve(arrived);
      if (failed.length) setNotice([...failed, ...arrived.length ? [`${count(arrived.length, 'Buch steht', 'Bücher stehen')} trotzdem im Regal.`] : []].join(' '));
      else setNotice(arrived.length === names.length ? '' : 'Mindestens eine Datei enthält keinen lesbaren Text.');
    } catch (err) { setNotice(explain(err)); }
    finally { setUploading(false); }
  }

  /** Neue Bücher fallen von oben an ihren Platz. */
  function shelve(sources: string[]) {
    if (!room || still || phase() !== 'idle') return;
    sources.slice(0, 6).forEach((source, i) => {
      const book = room!.find(source); if (!book) return;
      const r = room!.rect(book), el = document.createElement('div');
      room!.hide(book); room!.aim(book); pointed = performance.now() / 1000;
      el.className = 'falling';
      el.style.cssText = `left:${r.x}px;top:${r.y}px;width:${r.w}px;height:${r.h}px;background-image:url(${room!.spine(book)})`;
      document.body.append(el);
      el.animate([
        { transform: `translateY(${-r.y - r.h}px) rotate(-7deg)`, easing: 'cubic-bezier(.5,0,.9,.6)' },
        { transform: 'none', offset: .62, easing: 'ease-out' }, { transform: 'translateY(-14px) rotate(1.5deg)', offset: .78, easing: 'ease-in' }, { transform: 'none' },
      ], { duration: 820, delay: i * 160, fill: 'backwards' }).finished.finally(() => { el.remove(); room?.settle(book); });
    });
  }

  async function openBook(source: string, from: DOMRect, at?: Opening['at']) {
    const mine = ++reading;
    try {
      const pages = await readVolume(collection(), source);
      if (mine === reading) openTome({ source, from, at, pages });
    } catch (err) {
      if (mine !== reading) return;
      // Die Fundstelle selbst liegt schon vor, also lieber sie zeigen als nichts.
      if (at) openTome({ source, from, at, pages: [{ page: at.page ?? null, text: at.text }] }); else setNotice(explain(err));
    }
  }
  function openSheet(p: Passage, el: HTMLElement) {
    void openBook(p.source, el.getBoundingClientRect(), { page: p.page, start: p.start, text: p.text, mark: current() ? evidence(p.text, current()!.plain) : undefined });
  }
  function openSpine(b: Book) { const r = room!.rect(b); void openBook(b.source, new DOMRect(r.x, r.y, r.w, r.h)); }

  // --- Eingaben -----------------------------------------------------------

  function submit(e: SubmitEvent) {
    e.preventDefault();
    const q = prompt().trim();
    if (q && !writing() && volumes()) void ask(q);
  }
  function point(e: PointerEvent) {
    if (phase() !== 'idle' || !room) return;
    pointed = performance.now() / 1000;
    room.target = { x: e.clientX, y: Math.min(e.clientY, room.desk + 40) };
    const book = e.target === canvas ? room.bookAt(e.clientX, e.clientY) : undefined;
    canvas.style.cursor = book ? 'pointer' : ''; setSpine(book?.title ?? '');
  }
  const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes('Files') ?? false;
  function dragOver(e: DragEvent) { if (hasFiles(e)) { e.preventDefault(); setDragging(true); } }
  function dragLeave(e: DragEvent) { if (!e.relatedTarget) setDragging(false); }
  function drop(e: DragEvent) { if (hasFiles(e)) { e.preventDefault(); setDragging(false); void add([...e.dataTransfer!.files]); } }

  onSettled(() => {
    let gone = false;
    void load();
    // Die Buchrücken werden gezeichnet, also muss die Schrift vorher da sein.
    void document.fonts.load('600 16px Grenze').catch(() => undefined).then(() => {
      if (gone) return;
      room = new Room(canvas, still); room.onFrame = frame; room.fill(volumes() ?? []);
    });
    const listeners = new AbortController(), { signal } = listeners;
    addEventListener('pointermove', point, { signal });
    addEventListener('dragover', dragOver, { signal }); addEventListener('dragleave', dragLeave, { signal }); addEventListener('drop', drop, { signal });
    return () => { gone = true; listeners.abort(); abort.abort(); room?.dispose(); };
  });

  const plate = () => spine() && phase() === 'idle' ? spine() : volumes() ? count(volumes()!.length, 'Band', 'Bände') : '';
  /** Zieht den passenden Satz hervor, solange das Blatt gemeint ist. */
  function excerpt(p: Passage, n: number): { text: string; mark?: boolean }[] {
    const range = lit(n) ? evidence(p.text, focus()) : undefined;
    return range
      ? [{ text: p.text.slice(0, range[0]) }, { text: p.text.slice(...range), mark: true }, { text: p.text.slice(range[1]) }]
      : [{ text: p.text }];
  }

  const Line = (props: { s: Sentence }) => <><span role="button" tabindex="0" data-s={props.s.i}
    class={['sentence', { loose: props.s.loose, on: active() === props.s.i }]} innerHTML={props.s.html}
    onPointerEnter={e => { if (!writing() && e.pointerType === 'mouse') select(props.s.i); }}
    onFocus={() => { if (!writing()) select(props.s.i); }} onClick={() => { if (!writing()) select(props.s.i); }} />{' '}</>;

  return <div class={`room ${phase()}`}>
    <canvas aria-hidden="true" ref={el => { canvas = el; }}
      onClick={e => { const b = phase() === 'idle' ? room?.bookAt(e.clientX, e.clientY) : undefined; if (b) openSpine(b); }} />
    <header class="edge" ref={el => { edge = el; }}>
      <button type="button" class="name" onClick={home}>Lesesaal</button>
      <span class="plate">{plate()}</span>
      <Show when={collections().length > 1}><select aria-label="Sammlung" disabled={uploading()} value={collection()}
        onChange={e => { const name = e.currentTarget.value; home(); setPast([]); remember(name); void load(name); }}>
        <For each={collections()}>{c => <option value={c} selected={c === collection()}>{c}</option>}</For></select></Show>
      <button type="button" class="add" disabled={uploading() || !collections().length || !volumes()} onClick={() => picker.click()}>Buch dazustellen</button>
      <input class="hidden" type="file" multiple accept=".pdf,.txt" tabindex="-1" aria-label="Dateien" ref={el => { picker = el; }}
        onChange={() => { const files = [...picker.files ?? []]; picker.value = ''; void add(files); }} />
    </header>
    <Show when={phase() === 'idle'}><nav class={missing() === 'none' ? 'hidden' : `stock ${missing()}`} aria-label="Bestand"><For each={volumes() ?? []}>{v =>
      <button type="button" onFocus={() => { const b = room?.find(v.source); if (b) { pointed = performance.now() / 1000; room!.aim(b); setSpine(b.title); } }}
        onClick={e => { const b = room?.find(v.source); if (b) openSpine(b); else void openBook(v.source, e.currentTarget.getBoundingClientRect()); }}>{titleOf(v.source)}</button>}</For></nav></Show>

    <Show when={phase() === 'table'}><main class="spread">
      <section class="reading">
        <h1>{turn()?.question}</h1>
        <div class="answer" aria-live="polite" aria-busy={writing() ? 'true' : 'false'} ref={el => { answer = el; }}>
          <For each={blocks()} keyed={false}>{b => <Show when={b().kind !== 'raw'} fallback={<div class="raw" innerHTML={(b() as { html: string }).html} />}>
              <p class={{ item: b().kind === 'li', head: b().kind === 'h' }}><For each={(b() as { sentences: Sentence[] }).sentences ?? []} keyed={false}>{s => <Line s={s()} />}</For></p>
            </Show>}</For>
        </div>
        <Show when={turn()?.error}><p class="error" role="alert">{turn()!.error} <button type="button" onClick={() => void ask(turn()!.question)}>Noch einmal fragen</button></p></Show>
        <p class={['tally', { in: !writing() && loose() > 0 }]}>{loose() === 1 ? 'Ein Satz bleibt' : `${loose()} Sätze bleiben`} dunkel, weil keine Quelle dabeisteht.</p>
        <Show when={past().length}><div class="pile"><h2>Vorhin gefragt</h2>
          <For each={past()}>{t => <button type="button" onClick={() => void reopen(t)}>{t.question}</button>}</For></div></Show>
      </section>
      <section class="sheets" aria-label="Quellen" style={{ '--rows': Math.max(1, Math.ceil((turn()?.passages.length ?? 0) / 2) - 1) }}>
        <Show when={!writing() && !turn()?.passages.length}><p class="none">Dazu steht nichts im Regal.</p></Show>
        <For each={turn()?.passages ?? []}>{(p, i) => <article data-p={i()} role="button" tabindex="0" aria-label={`${titleOf(p.source)} aufschlagen`}
          class={['sheet', { on: lit(i()), unused: !writing() && used().size > 0 && !used().has(i()), solo: slot(i()).solo }]}
          style={{ '--row': slot(i()).row, '--col': slot(i()).col, rotate: `${TILT[i() % TILT.length]}deg` }}
          onClick={e => openSheet(p, e.currentTarget)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openSheet(p, e.currentTarget); } }}>
          <header><span>{titleOf(p.source)}</span><Show when={p.page !== undefined}><span>Seite {p.page! + 1}</span></Show></header>
          <div class="excerpt"><For each={excerpt(p, i())}>{part => part.mark ? <mark>{flow(part.text)}</mark> : <span>{flow(part.text)}</span>}</For></div>
          <div class="cover" aria-hidden="true" />
        </article>}</For>
      </section>
    </main></Show>

    <svg class="threads" aria-hidden="true" ref={el => { threads = el as SVGSVGElement; }}>
      <For each={Array.from({ length: THREADS })}>{() => <g><path class="glow" pathLength="1" /><path class="core" pathLength="1" /><circle r="3" /></g>}</For>
    </svg>

    <div class="ask">
      <form onSubmit={submit}>
        <label class="hidden" for="q">Deine Frage</label>
        <input id="q" autocomplete="off" placeholder={phase() === 'idle' ? 'Was willst du wissen?' : 'Frag weiter'} value={prompt()} readonly={phase() === 'search'}
          onInput={e => { setPrompt(e.currentTarget.value); if (volumes()) setNotice(''); }} />
        <button disabled={writing() || !prompt().trim() || !volumes()}>Fragen</button>
      </form>
      <p class="notice" role="status">{notice()}</p>
      <Show when={phase() === 'idle'}><div class="starters">
        <Show when={volumes()?.length === 0 && collections().length}><span>Das Regal ist noch leer. Zieh ein PDF oder eine Textdatei hierher.</span></Show>
        <For each={past().slice(0, 3)}>{t => <button type="button" onClick={() => void reopen(t)}>{t.question}</button>}</For>
      </div></Show>
    </div>
    <Show when={dragging()}><div class="dropping">Loslassen, dann steht es im Regal.</div></Show>
    <Tome ref={open => { openTome = open; }} />
  </div>;
}

const dispose = render(() => <App />, document.getElementById('app')!);
import.meta.hot?.dispose(dispose);
