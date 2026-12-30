import DOMPurify from 'dompurify';
import { marked, type Token, type Tokens } from 'marked';

/** `i` zählt über die ganze Antwort, `cites` sind Nummern von Fundstellen. `loose` ist eine Aussage ohne Quelle, keine Überschrift. */
export type Sentence = { i: number; html: string; plain: string; cites: number[]; loose: boolean };
export type Block = { kind: 'p' | 'h' | 'li'; sentences: Sentence[] } | { kind: 'raw'; html: string };

// Das Modell soll [0] schreiben, liefert aber auch [0, 2] oder [${0}].
const CITE = /\s*\[\$?\{?(\d+(?:\s*,\s*\d+)*)\}?\]/g;
const CITES = new RegExp(CITE.source);
const segmenter = new Intl.Segmenter('de', { granularity: 'sentence' });
// Hier endet kein Satz: Abkürzungen, Initialen und Ordnungszahlen wie »14. März«.
const OPEN = /(?:^|[\s(])(?:bzw|ca|vgl|usw|etc|evtl|ggf|inkl|sog|bspw|Nr|Abs|Abb|Art|Kap|Bd|Hrsg|Dr|Prof|St|Mio|Mrd|al|vs|Fig|Eq|Sec|No|approx|\p{L}|\d{1,2})\.\s*$/iu;
// Mitten in einem Link oder Bild ebenso wenig, auch wenn die Adresse ein Fragezeichen enthält.
const LINK = /!\[$|\]\([^)\s]*$/;
// Nach »[0].« endet ein Satz immer, auch wenn der nächste mit einer Zahl oder hinter einem Tag beginnt.
const CLOSERS = '(?:["“”«»\'’)*_]|</\\w+>)*';
const CLOSED = new RegExp(`(?<=\\d\\}?\\]${CLOSERS}[.!?…]${CLOSERS}(?:\\s+|(?=<br)))(?=\\S)`);
const TRAILING = new RegExp(`([.!?…]${CLOSERS})((?:\\s*\\[\\$?\\{?\\d+(?:\\s*,\\s*\\d+)*\\}?\\])+)`, 'g');

/** Teilt einen Text lückenlos in Sätze. */
function split(text: string): string[] {
  const parts: string[] = [];
  for (const { segment, fresh } of text.split(CLOSED).flatMap(t => [...segmenter.segment(t)].map((s, i) => ({ segment: s.segment, fresh: i === 0 && /[\p{L}\d]/u.test(s.segment) })))) {
    const last = parts.length - 1;
    if (last >= 0 && !fresh && (LINK.test(parts[last]) || OPEN.test(parts[last].replace(CITE, '')) && !CITES.test(parts[last]) || !/\p{L}/u.test(segment.replace(CITE, '').replace(/<[^>]*>/g, '')))) parts[last] += segment;
    else parts.push(segment);
  }
  return parts;
}
// Keine Bilder, Formulare oder Styles: Ein präpariertes Dokument könnte das Modell sonst dazu bringen, Inhalte an fremde Server zu schicken.
const clean = (html: string) => DOMPurify.sanitize(html, {
  ALLOWED_TAGS: ['a', 'b', 'blockquote', 'br', 'code', 'del', 'em', 'hr', 'i', 'p', 'pre', 'strong', 'sub', 'sup', 'table', 'tbody', 'td', 'th', 'thead', 'tr'],
  ALLOWED_ATTR: ['href', 'title'],
});
/** Ohne Quellennummern. Sie gelten nur für die Antwort, in der sie stehen. */
export const uncite = (text: string) => text.replace(CITE, '');

/** Läuft Fett oder Code über mehrere Sätze, bekommt jeder Satz seine eigene Auszeichnung. */
function closeMarks(parts: string[]): string[] {
  for (const mark of ['**', '`']) {
    let open = false;
    parts = parts.map(part => {
      let text = part;
      if (open) {
        const rest = part.trimStart();
        if (rest.startsWith(mark)) { text = ' ' + rest.slice(mark.length); open = false; } else text = mark + rest;
      }
      open = text.split(mark).length % 2 === 0;
      return open ? text.trimEnd() + mark : text;
    });
  }
  return parts;
}

function sentences(text: string, next: () => number, known: number, heading: boolean): Sentence[] {
  // »Satz. [0]« und »„Satz.“ [0]« gehören zu diesem Satz, nicht zum nächsten.
  const moved = text.replace(TRAILING, '$2$1');
  return closeMarks(split(moved)).map(part => {
    const cites = [...part.matchAll(CITE)].flatMap(m => m[1].split(',').map(Number)).filter(n => n < known);
    const plain = uncite(part).trim();
    const label = heading || /:[*_]*$/.test(plain);
    return { i: next(), html: clean(marked.parseInline(plain, { async: false })), plain, cites: [...new Set(cites)], loose: !cites.length && !label };
  });
}

/** Zerlegt die Antwort in Absätze und Sätze mit ihren Quellen. Verkraftet auch halbe Antworten. */
export function parseAnswer(markdown: string, known: number): Block[] {
  let count = 0;
  const next = () => count++;
  const walk = (tokens: Token[], kind: 'p' | 'li'): Block[] => tokens.flatMap((t): Block[] => {
    if (t.type === 'space') return [];
    if (t.type === 'list') return (t as Tokens.List).items.flatMap(item => walk(item.tokens, 'li'));
    if (t.type === 'blockquote') return walk((t as Tokens.Blockquote).tokens, kind);
    if (t.type === 'paragraph' || t.type === 'text' || t.type === 'heading')
      return [{ kind: t.type === 'heading' ? 'h' : kind, sentences: sentences((t as Tokens.Text).text, next, known, t.type === 'heading') }];
    return [{ kind: 'raw', html: clean(marked.parser([t])) }];
  });
  return walk(marked.lexer(markdown.replace(/\[[^\]\s]{0,8}$/, '')), 'p');
}

const words = (s: string) => new Set((s.toLowerCase().match(/\p{L}{4,}|\d{2,}/gu) ?? []).map(w => w.slice(0, 7)));

/** Der Satz der Fundstelle, der am ehesten zum Antwortsatz passt. Eine Schätzung über gemeinsame Wörter, sonst nichts. */
export function evidence(passage: string, sentence: string): [number, number] | undefined {
  const wanted = words(sentence);
  let best: [number, number] | undefined, top = 1, end = 0;
  for (const segment of split(passage.replace(/\s/g, ' '))) {
    const index = end; end += segment.length;
    let score = 0;
    for (const w of words(segment)) if (wanted.has(w)) score += /\d/.test(w) ? 1.5 : 1;
    if (score > top) { top = score; best = [index, index + segment.trimEnd().length]; }
  }
  return best;
}

/** Macht aus den harten Zeilenumbrüchen eines PDFs wieder Fließtext. */
export const flow = (s: string) => s.replace(/\r/g, '').replace(/(\p{L})(?:[\u00ad\ufffe]\n?|-\n)(?=\p{Ll})/gu, '$1').replace(/[\u00ad\ufffe]/g, '-').replace(/([^\n])\n(?!\n)/g, '$1 ');
