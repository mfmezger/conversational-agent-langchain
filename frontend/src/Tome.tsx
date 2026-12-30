import { createSignal, flush, For, Show } from 'solid-js';
import { titleOf, type Leaf } from './api';
import { flow } from './text';

export type Opening = { source: string; pages: Leaf[]; at?: { page?: number; start?: number; text: string; mark?: [number, number] }; from: DOMRect };

const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const EASE = 'cubic-bezier(.16,1,.3,1)';

/** Steht derselbe Text mehrmals auf der Seite, zählt die gespeicherte Position. */
function locate(page: string, text: string, start = 0) {
  const at = [...page].slice(0, start).join('').length;
  return page.startsWith(text, at) ? at : page.indexOf(text);
}

/** Ein aufgeschlagenes Buch. `ref` liefert die Funktion zum Öffnen. */
export function Tome(props: { ref: (open: (o: Opening) => void) => void }) {
  const [opening, setOpening] = createSignal<Opening>();
  const [index, setIndex] = createSignal(0);
  const [span, setSpan] = createSignal(2);
  let dialog!: HTMLDialogElement, tome!: HTMLDivElement;

  const pages = () => opening()?.pages ?? [];
  const visible = () => pages().slice(index(), index() + span());
  const cited = (leaf: Leaf) => { const at = opening()?.at; return at && (leaf.page ?? undefined) === at.page ? at : undefined; };

  /** Zerlegt eine Seite in Text, Fundstelle und den passenden Satz darin. */
  function pieces(leaf: Leaf): { text: string; kind?: 'passage' | 'mark' }[] {
    const at = cited(leaf), start = at ? locate(leaf.text, at.text, at.start) : -1;
    if (!at || start < 0) return [{ text: leaf.text }];
    const end = start + at.text.length, [a, b] = at.mark ? [start + at.mark[0], start + at.mark[1]] : [end, end];
    return [
      { text: leaf.text.slice(0, start) }, { text: leaf.text.slice(start, a), kind: 'passage' as const },
      { text: leaf.text.slice(a, b), kind: 'mark' as const }, { text: leaf.text.slice(b, end), kind: 'passage' as const }, { text: leaf.text.slice(end) },
    ].filter(p => p.text);
  }

  function showPassage() {
    for (const body of tome.querySelectorAll<HTMLElement>('.leaf-body')) {
      const hit = body.querySelector<HTMLElement>('mark') ?? body.querySelector<HTMLElement>('.passage');
      body.scrollTop = hit ? hit.offsetTop - body.clientHeight * .3 : 0;
    }
  }

  function open(o: Opening) {
    const wide = innerWidth >= 820 && o.pages.length > 1;
    const found = Math.max(0, o.at ? o.pages.findIndex(p => (p.page ?? undefined) === o.at!.page) : 0);
    setOpening(o); setSpan(wide ? 2 : 1); setIndex(wide ? found - found % 2 : found); flush();
    dialog.showModal(); showPassage();
    if (still) return;
    // Das Blatt wächst vom Tisch hoch, dann klappt die linke Seite auf.
    const leaf = tome.querySelector<HTMLElement>('.leaf:last-child')!.getBoundingClientRect(), box = tome.getBoundingClientRect();
    const sx = o.from.width / leaf.width, sy = o.from.height / leaf.height;
    const grow = `translate(${o.from.x - box.x - (leaf.x - box.x) * sx}px, ${o.from.y - box.y - (leaf.y - box.y) * sy}px) scale(${sx},${sy})`;
    tome.animate([{ transform: grow }, { transform: 'none' }], { duration: 620, easing: EASE });
    if (visible().length > 1) tome.querySelector('.leaf')!.animate(
      [{ transform: 'rotateY(90deg)', opacity: 0 }, { transform: 'rotateY(90deg)', opacity: 0, offset: .3 }, { transform: 'rotateY(88deg)', opacity: 1, offset: .31, easing: 'cubic-bezier(.3,0,.1,1)' }, { transform: 'none' }], { duration: 850 });
  }
  props.ref(open);

  function turn(by: 1 | -1) {
    const next = index() + by * span();
    if (next < 0 || next >= pages().length) return;
    setIndex(next); flush(); showPassage();
    const leaves = tome.querySelectorAll('.leaf'), leaf = by > 0 ? leaves[0] : leaves[leaves.length - 1];
    if (!still) leaf.animate(span() === 1 ? [{ transform: `translateX(${by * 30}px)`, opacity: 0 }, {}] : [{ transform: `rotateY(${by * 90}deg)` }, { transform: 'none' }],
      { duration: 420, easing: EASE });
  }

  async function close() {
    if (!still) await tome.animate([{}, { transform: 'translateY(30px) scale(.94)', opacity: 0 }], { duration: 170, easing: 'ease-in' }).finished;
    dialog.close();
  }

  const number = (leaf: Leaf) => leaf.page === null ? '' : `Seite ${leaf.page + 1}`;

  return <dialog class="viewer" aria-labelledby="tome-title" ref={el => { dialog = el; }}
    onCancel={e => { e.preventDefault(); void close(); }} onClick={e => { if (e.target === dialog) void close(); }}
    onKeyDown={e => { if (e.key === 'ArrowRight') turn(1); if (e.key === 'ArrowLeft') turn(-1); }}>
    <div class="viewer-bar">
      <h2 id="tome-title">{titleOf(opening()?.source ?? '')}</h2>
      <Show when={pages().length > span()}>
        <button type="button" disabled={index() === 0} onClick={() => turn(-1)}>Zurückblättern</button>
        <button type="button" disabled={index() + span() >= pages().length} onClick={() => turn(1)}>Weiterblättern</button>
      </Show>
      <button type="button" onClick={() => void close()}>Zuklappen</button>
    </div>
    <div class={['tome', { double: span() === 2 }]} ref={el => { tome = el; }}>
      <For each={visible()}>{leaf => <section class="leaf" aria-label={number(leaf) || 'Text'}>
        <div class="leaf-body" tabindex="0"><For each={pieces(leaf)}>{p => p.kind === 'mark' ? <mark>{flow(p.text)}</mark>
          : <span class={{ passage: p.kind === 'passage' }}>{flow(p.text)}</span>}</For></div>
        <footer>{number(leaf)}</footer>
      </section>}</For>
    </div>
  </dialog>;
}
