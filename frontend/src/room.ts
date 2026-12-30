// Der Raum: Das Regal wird einmal als Farb- und Reliefbild gezeichnet,
// der Shader beleuchtet es danach pro Bild mit einer beweglichen Lampe.
import { titleOf, type Volume } from './api';

export type Book = Volume & { title: string; x: number; y: number; w: number; h: number };
type Hit = { book: Book; glow: number; gone: number; glowTo: number; goneTo: number };

const VERT = `#version 300 es
in vec2 a; void main(){ gl_Position = vec4(a,0.,1.); }`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes; uniform float uDpr, uTime, uDesk, uShelf, uPower;
uniform vec2 uLamp;
uniform sampler2D uAlb, uNrm;
uniform vec4 uHit[6]; uniform vec2 uHitS[6];
out vec4 o;

float hash(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p,p+45.32); return fract(p.x*p.y); }
float noise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }

const vec3 WARM = vec3(1.,.66,.31);
const vec3 NIGHT = vec3(.17,.28,.62);

vec3 shelf(vec2 p){
  float lift = 0., glow = 0., gone = 0.;
  for(int i=0;i<6;i++){
    vec4 r = uHit[i]; float up = 9.*uHitS[i].x;
    if(p.x>=r.x && p.x<r.x+r.z && p.y>=r.y-up && p.y<r.y+r.w){ glow=uHitS[i].x; gone=uHitS[i].y; lift=up; if(p.y>r.y+r.w-up) gone=1.; }
  }
  vec2 q = p + vec2(0.,lift), size = vec2(uRes.x,uShelf);
  vec3 alb = pow(texture(uAlb,q/size).rgb, vec3(2.2));
  vec3 nt = texture(uNrm,q/size).rgb;
  vec3 n = normalize(vec3(nt.xy*2.-1., .75));
  float hgt = nt.z*26.;
  vec3 lp = vec3(uLamp.x, uLamp.y - uDesk + uShelf, 95.);
  vec3 d = lp - vec3(p,hgt); float dist = length(d.xy); vec3 l = normalize(d);

  // Schatten: vom Punkt zur Lampe laufen und schauen, ob etwas davor steht.
  float sh = 1.; float reach = min(dist, 90.); vec2 dir = d.xy/max(dist,.001); float slope = d.z/max(dist,.001);
  float jit = hash(gl_FragCoord.xy);
  for(int i=0;i<12;i++){
    float t = reach*(float(i)+jit)/12.;
    float z = texture(uNrm,(q+dir*t)/size).z*26.;
    sh = min(sh, 1.-smoothstep(0.,7., z-(hgt+slope*t)-1.));
  }
  float rad = min(uRes.x*.34, 330.);
  float fall = exp(-dist*dist/(rad*rad*.42)) + .07*exp(-dist/(rad*1.3));
  float diff = max(dot(n,l),0.);
  float gold = smoothstep(.22,.42,max(alb.r,max(alb.g,alb.b)));
  float spec = pow(max(dot(n,normalize(l+vec3(0,0,1))),0.), 26.)*(.05+gold*1.5);
  vec3 c = alb*NIGHT*(.05+.13*nt.z)*(.55+.45*n.x*-1.+.25);
  c += (alb*diff*6. + spec*1.1)*WARM*fall*sh*uPower;
  c += (alb*1.5+gold*.45)*WARM*glow;
  return c*(1.-gone*.95);
}

vec3 desk(vec2 p){
  float y = p.y-uDesk;
  float g = noise(vec2(p.x*.006, y*.22))*.6 + noise(vec2(p.x*.02+9., y*.9))*.4;
  vec3 alb = mix(vec3(.030,.040,.075), vec3(.060,.062,.095), g);
  vec2 lp = uLamp; lp.y = max(lp.y, uDesk+60.);
  vec2 d = (p-lp)*vec2(1.,1.25);
  float pool = exp(-dot(d,d)/(360.*360.));
  vec3 c = alb*NIGHT*.42 + alb*WARM*pool*uPower*1.15;
  // Licht, das vom Regal auf die Tischkante fällt
  float edge = exp(-y*.55)*exp(-pow((p.x-uLamp.x)/340.,2.));
  c += WARM*edge*.4*uPower;
  c *= mix(.35,1.,smoothstep(0.,46.,y)) + edge;
  return c;
}

float dust(vec2 p){
  float s = 0.;
  for(int k=0;k<2;k++){
    float f=float(k); vec2 q = p/(74.+50.*f) + vec2(uTime*.045+f*7., uTime*-.028+f*3.);
    vec2 id=floor(q), u=fract(q)-.5; float h=hash(id);
    vec2 off=vec2(hash(id+3.)-.5,hash(id+8.)-.5)*.8;
    s += step(.55,h)*smoothstep(.022,.0,length(u-off))*(.5+.5*sin(uTime*(.5+h)+h*40.));
  }
  return s;
}

void main(){
  vec2 p = vec2(gl_FragCoord.x, uRes.y*uDpr-gl_FragCoord.y)/uDpr;
  vec3 c = p.y<uDesk ? shelf(vec2(p.x, p.y-uDesk+uShelf)) : desk(p);
  vec2 d = p-uLamp;
  float halo = exp(-dot(d,d)/(210.*210.));
  c += WARM*halo*.012*uPower + WARM*dust(p)*halo*.30*uPower;
  c = 1.-exp(-c*1.9);
  c = pow(c, vec3(1./2.2));
  o = vec4(c + (hash(gl_FragCoord.xy+fract(uTime))-.5)/160., 1.);
}`;

const seeded = (s: string) => {
  let h = 2166136261;
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909)) >>> 0) / 4294967296;
};
/** Reihen wie »Bericht 2024« teilen sich Einband und Titel, das Jahr steht unten. */
const stem = (t: string) => t.replace(/ (?:19|20)\d{2}$/, '') || t;
const CLOTH = ['#5b1f24', '#23443c', '#22345f', '#6b4a1c', '#452a4d', '#1f4c59', '#3a3d45', '#6a3320', '#4b5230', '#2c2f52', '#59303f', '#6d5a3c'];
const GOLD = '#eac27a';

const lerpTo = (dt: number, k: number) => 1 - Math.exp(-dt * k);

export class Room {
  books: Book[] = [];
  lamp = { x: innerWidth * .3, y: innerHeight * .3, vx: 0, vy: 0 };
  target = { x: innerWidth * .3, y: innerHeight * .3 };
  power = 0; powerTo = 1;
  /** 0 = vor dem Regal, 1 = am Tisch */
  lean = 0; leanTo = 0;
  desk = 0; shelf = 0;
  onFrame?: (time: number) => void;
  private hits: Hit[] = [];
  private volumes: Volume[] = [];
  private must = new Set<string>();
  private gl: WebGL2RenderingContext | null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private albedo = document.createElement('canvas');
  private relief = document.createElement('canvas');
  private last = 0;
  private raf = 0;
  private abort = new AbortController();

  constructor(private canvas: HTMLCanvasElement, private still: boolean) {
    this.gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
    try { if (this.gl) this.setup(this.gl); } catch (err) { console.error(err); this.gl = null; }
    this.resize();
    addEventListener('resize', () => this.resize(), { signal: this.abort.signal });
    this.raf = requestAnimationFrame(this.tick);
  }

  /** Was das Regal nicht zeigen kann: alles ohne WebGL2, sonst Bände, für die der Platz fehlt. */
  get missing(): 'all' | 'some' | 'none' { return !this.gl ? 'all' : this.books.length < this.volumes.length ? 'some' : 'none'; }

  dispose() { cancelAnimationFrame(this.raf); this.abort.abort(); }

  static topDesk = () => innerWidth < 820 ? 92 : 128;

  bookAt(x: number, y: number) {
    if (!this.gl) return;
    const sy = y - this.desk + this.shelf;
    return this.books.find(b => x >= b.x && x < b.x + b.w && sy >= b.y && sy < b.y + b.h);
  }
  find(source: string) { return this.books.find(b => b.source === source); }
  /** Stellt die Bände ins Regal. Bände aus `must` stehen auch dann drin, wenn der Platz nicht für alle reicht. */
  fill(volumes: Volume[], must: string[] = []) { this.volumes = volumes; this.must = new Set(must); this.redraw(); }
  /** Lässt die Lücke eines Buchs dunkel, bis es mit `settle` ankommt. */
  hide(b: Book) { this.hits.push({ book: b, glow: 1, gone: 1, glowTo: 1, goneTo: 1 }); }
  settle(b: Book) { for (const h of this.hits) if (h.book.source === b.source) { h.gone = h.goneTo = 0; h.glowTo = 0; } }
  /** Position eines Buchs im Fenster. */
  rect(b: Book) { return { x: b.x, y: b.y + this.desk - this.shelf, w: b.w, h: b.h }; }
  aim(b: Book) { const r = this.rect(b); this.target = { x: r.x + r.w / 2, y: r.y + r.h * .42 }; }
  light(b: Book) { if (!this.hits.some(h => h.book === b)) this.hits.push({ book: b, glow: 0, gone: 0, glowTo: 1, goneTo: 0 }); }
  take(b: Book) { const h = this.hits.find(h => h.book === b); if (h) h.goneTo = 1; }
  clear() { this.hits = []; }

  /** Ausschnitt eines Buchrückens als Bild, für den Flug auf den Tisch. */
  spine(b: Book) {
    const k = this.albedo.width / innerWidth, c = document.createElement('canvas');
    c.width = Math.ceil(b.w * k); c.height = Math.ceil(b.h * k);
    c.getContext('2d')!.drawImage(this.albedo, b.x * k, b.y * k, b.w * k, b.h * k, 0, 0, c.width, c.height);
    return c.toDataURL();
  }

  private setup(gl: WebGL2RenderingContext) {
    const program = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'Shader');
      gl.attachShader(program, s);
    }
    gl.linkProgram(program); gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const a = gl.getAttribLocation(program, 'a');
    gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
    for (const n of ['uRes', 'uDpr', 'uTime', 'uDesk', 'uShelf', 'uPower', 'uLamp', 'uAlb', 'uNrm', 'uHit', 'uHitS'])
      this.u[n] = gl.getUniformLocation(program, n);
    for (let i = 0; i < 2; i++) {
      gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    }
  }

  private resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(innerWidth * dpr); this.canvas.height = Math.round(innerHeight * dpr);
    this.shelf = Math.round(innerHeight * .64);
    this.desk = this.deskGoal();
    this.gl?.viewport(0, 0, this.canvas.width, this.canvas.height);
    this.redraw();
  }

  private redraw() {
    this.draw(this.canvas.width / innerWidth);
    // Laufende Treffer auf die neu gesetzten Bücher umhängen
    this.hits = this.hits.flatMap(h => { const book = this.find(h.book.source); return book ? [{ ...h, book }] : []; });
    const gl = this.gl; if (!gl) return;
    [this.albedo, this.relief].forEach((c, i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    });
  }

  private deskGoal() { return this.shelf + (Room.topDesk() - this.shelf) * this.lean; }

  /** Je mehr Text, desto dicker das Buch. */
  private widthOf(v: Volume, k: number) { return Math.round((24 + Math.min(34, Math.sqrt(v.chunks) * 3.2)) * k); }

  private layout() {
    const W = innerWidth, H = this.shelf, pad = 14, scale = (n: number) => H / n / 172;
    // Wenige Bücher werden größer, aber nicht beliebig groß.
    const fewest = Math.max(1, Math.ceil(H / 172 / 1.9));
    let rows = Math.max(fewest, Math.round(H / 172));
    while (rows > fewest && this.volumes.reduce((s, v) => s + this.widthOf(v, scale(rows)), 0) < rows * W * .93) rows--;
    const k = scale(rows), rowH = H / rows, board = Math.round(9 * k);

    const capacity = rows * (W - pad * 2 - 40), keep = new Set<Volume>();
    let used = 0;
    for (const v of [...this.volumes.filter(v => this.must.has(v.source)), ...this.volumes]) {
      const w = this.widthOf(v, k);
      if (keep.has(v) || used + w > capacity) continue;
      keep.add(v); used += w;
    }
    const filled: Book[][] = [[]]; let x = pad;
    for (const v of this.volumes.filter(v => keep.has(v))) {
      const title = titleOf(v.source), w = this.widthOf(v, k), r = seeded(stem(title) + 'h');
      if (x + w > W - pad && filled.length < rows) { filled.push([]); x = pad; }
      filled.at(-1)!.push({ ...v, title, x, y: 0, w, h: Math.round((rowH - board) * (.76 + r() * .17)) });
      x += w;
    }
    // Ein einzelnes, kaum gefülltes Brett steht mittig direkt über dem Tisch.
    const shift = filled.length === 1 ? Math.max(0, (W - x - pad) / 2) : 0;
    filled.forEach((row, i) => {
      const floor = Math.round((rows - filled.length + i + 1) * rowH - board);
      for (const b of row) { b.x = Math.round(b.x + shift); b.y = floor - b.h; }
    });
    this.books = filled.flat();
    return { rows, rowH, board, k };
  }

  private draw(dpr: number) {
    const { rows, rowH, board, k } = this.layout(), W = innerWidth, H = this.shelf;
    const [a, n] = [this.albedo, this.relief].map(c => {
      c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
      const x = c.getContext('2d')!; x.scale(dpr, dpr); return x;
    });
    a.fillStyle = '#15161d'; a.fillRect(0, 0, W, H);
    n.fillStyle = 'rgb(128,128,0)'; n.fillRect(0, 0, W, H);
    for (let r = 0; r < rows; r++) {
      const y = Math.round((r + 1) * rowH - board);
      a.fillStyle = '#4a3527'; a.fillRect(0, y, W, board);
      a.fillStyle = '#2b1f1a'; a.fillRect(0, y + board - 2, W, 2);
      const g = n.createLinearGradient(0, y, 0, y + board);
      g.addColorStop(0, 'rgb(128,40,255)'); g.addColorStop(.3, 'rgb(128,128,255)'); g.addColorStop(1, 'rgb(128,190,255)');
      n.fillStyle = g; n.fillRect(0, y, W, board);
    }
    for (const b of this.books) this.drawBook(a, n, b, k);
  }

  private drawBook(a: CanvasRenderingContext2D, n: CanvasRenderingContext2D, b: Book, k: number) {
    const name = stem(b.title), isSeries = name !== b.title, r = seeded(name + '#');
    const { x, y, w, h } = b, depth = Math.round(150 + seeded(b.title)() * 70);
    a.fillStyle = CLOTH[Math.floor(r() * CLOTH.length)]; a.fillRect(x, y, w, h);
    // Leinenstruktur
    const f = seeded(b.title + 'f');
    for (let i = 0; i < h / 2; i++) { a.fillStyle = f() > .5 ? '#ffffff0a' : '#00000018'; a.fillRect(x, y + f() * h, w, 1); }
    a.fillStyle = '#00000066'; a.fillRect(x + w - 1, y, 1, h);

    const g = n.createLinearGradient(x, 0, x + w, 0);
    for (const [s, v] of [[0, 14], [.14, 70], [.5, 128], [.86, 186], [1, 242]]) g.addColorStop(s, `rgb(${v},128,${s === 0 || s === 1 ? depth - 40 : depth})`);
    n.fillStyle = g; n.fillRect(x, y, w, h);

    const style = Math.floor(r() * 3), inset = Math.round(h * .09);
    const band = (by: number) => {
      a.fillStyle = GOLD; a.fillRect(x + 3, by, w - 6, 1.5);
      if (style === 1) a.fillRect(x + 3, by + 4, w - 6, 1);
      if (style === 2) { // erhabener Bund
        n.fillStyle = `rgb(128,30,${depth + 20})`; n.fillRect(x + 1, by - 4, w - 2, 3);
        n.fillStyle = `rgb(128,226,${depth + 20})`; n.fillRect(x + 1, by + 3, w - 2, 3);
      }
    };
    band(y + inset); band(y + h - inset - 3);

    const year = isSeries ? b.title.slice(-4) : '';
    a.textAlign = 'center'; a.textBaseline = 'middle'; a.fillStyle = GOLD;
    let room = h - inset * 2 - 18;
    if (year) {
      a.font = `600 ${Math.min(13 * k, w * .46)}px Grenze`; a.fillText(year, x + w / 2, y + h - inset - 14); room -= 20 * k;
    }
    let size = Math.min(21 * k, w * .56), label = name;
    const wide = () => { a.font = `600 ${size}px Grenze`; return a.measureText(label).width > room; };
    while (wide() && size > 11) size -= .5;
    while (wide() && label.length > 4) label = label.slice(0, -2).trimEnd() + '…';
    a.save(); a.translate(x + w / 2 + 1, y + inset + 9 + room / 2); a.rotate(-Math.PI / 2); a.fillText(label, 0, 0); a.restore();
  }

  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick);
    const dt = Math.min(.05, (now - this.last) / 1000 || .016); this.last = now;
    const l = this.lamp;
    if (this.still) {
      l.x = this.target.x; l.y = this.target.y; this.power = this.powerTo; this.lean = this.leanTo;
      for (const h of this.hits) { h.glow = h.glowTo; h.gone = h.goneTo; }
    } else {
      // Zwei Halbschritte halten die Feder auch bei wenigen Bildern stabil
      for (let i = 0; i < 2; i++) {
        l.vx += ((this.target.x - l.x) * 95 - l.vx * 16) * dt / 2; l.vy += ((this.target.y - l.y) * 95 - l.vy * 16) * dt / 2;
        l.x += l.vx * dt / 2; l.y += l.vy * dt / 2;
      }
      this.power += (this.powerTo - this.power) * lerpTo(dt, 2.6);
      this.lean += (this.leanTo - this.lean) * lerpTo(dt, 5.5);
      for (const h of this.hits) { h.glow += (h.glowTo - h.glow) * lerpTo(dt, 13); h.gone += (h.goneTo - h.gone) * lerpTo(dt, 16); }
    }
    this.desk = this.deskGoal() - scrollY;
    this.onFrame?.(now / 1000);
    const gl = this.gl; if (!gl) return;
    const rects = new Float32Array(24), states = new Float32Array(12);
    this.hits.slice(0, 6).forEach((h, i) => { rects.set([h.book.x, h.book.y, h.book.w, h.book.h], i * 4); states.set([h.glow, h.gone], i * 2); });
    gl.uniform2f(this.u.uRes, innerWidth, innerHeight);
    gl.uniform1f(this.u.uDpr, this.canvas.width / innerWidth);
    gl.uniform1f(this.u.uTime, this.still ? 0 : now / 1000 % 1000);
    gl.uniform1f(this.u.uDesk, this.desk); gl.uniform1f(this.u.uShelf, this.shelf);
    gl.uniform1f(this.u.uPower, this.power); gl.uniform2f(this.u.uLamp, l.x, l.y);
    gl.uniform1i(this.u.uAlb, 0); gl.uniform1i(this.u.uNrm, 1);
    gl.uniform4fv(this.u.uHit, rects); gl.uniform2fv(this.u.uHitS, states);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
}
