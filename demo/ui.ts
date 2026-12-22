// The interface's parts: the scene picker (labels on a rope), choices shown as rows of buttons, load
// bars. The <select> elements stay the state (scripts and the scenes read and set them); the
// buttons only mirror them.

export const num = (v: number, d = 1) => v.toFixed(d).replace('.', ',');
/** Load over strength as a colour: green, yellow, red. */
export const loadColor = (q: number) => `hsl(${140 - 140 * Math.min(Math.max(q, 0), 1)} 68% 52%)`;
/** A bar for load / strength q, with a tick at the largest so far. */
export const loadBar = (q: number, peak = -1) => `<div class="load"><i style="width:${100 * Math.min(q, 1)}%;background:${loadColor(q)}"></i>` +
  (peak >= 0 ? `<u style="left:${100 * Math.min(peak, 1)}%"></u>` : '') + '</div>';
export const kv = (rows: [string, string][]) => `<div class="kv">${rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('')}</div>`;

const mirrors: (() => void)[] = [];
export function syncChips() { for (const f of mirrors) f(); }

/** Shows a select as a row of buttons in its place; follows its options, value and visibility. */
export function chips(sel: HTMLSelectElement, label: string, cls = '') {
  const box = document.createElement('div');
  box.className = `chips ${cls}`; box.setAttribute('role', 'group'); box.setAttribute('aria-label', label);
  sel.classList.add('src'); sel.after(box);
  let sig = '';
  const sync = () => {
    const opts = Array.from(sel.options), s = opts.map((o) => o.value + o.textContent).join('|');
    box.style.display = sel.style.display === 'none' || opts.length === 0 ? 'none' : '';
    if (s !== sig) {
      sig = s;
      box.replaceChildren(...opts.map((o) => {
        const b = document.createElement('button');
        b.type = 'button'; b.textContent = o.textContent; b.dataset.v = o.value;
        b.onclick = () => { if (sel.value !== o.value) { sel.value = o.value; sel.dispatchEvent(new Event('change')); syncChips(); } };
        return b;
      }));
    }
    for (const b of Array.from(box.children) as HTMLElement[]) b.setAttribute('aria-pressed', String(b.dataset.v === sel.value));
  };
  mirrors.push(sync); sync();
}

/** The rope and its law, from a select whose values are `nylon`, `nylon_learned`, ... */
export function ropePicker(sel: HTMLSelectElement, oneLaw: () => boolean) {
  const ropes = document.createElement('div'), law = document.createElement('div');
  ropes.className = 'chips ropes'; law.className = 'chips';
  ropes.setAttribute('role', 'group'); ropes.setAttribute('aria-label', 'İp'); law.setAttribute('role', 'group'); law.setAttribute('aria-label', 'Malzeme modeli');
  sel.classList.add('src'); sel.after(ropes, law);
  const has = (v: string) => Array.from(sel.options).some((o) => o.value === v);
  const set = (v: string) => { if (has(v) && v !== sel.value) { sel.value = v; sel.dispatchEvent(new Event('change')); syncChips(); } };
  const base = () => sel.value.replace(/_learned$/, ''), learned = () => sel.value.endsWith('_learned');
  for (const [k, n] of [['nylon', 'Naylon'], ['polyester', 'Polyester'], ['steel', 'Çelik'], ['shockcord', 'Kordon']]) {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.v = k; b.innerHTML = `<span class="sw sw-${k}"></span>${n}`;
    b.onclick = () => set(k + (learned() ? '_learned' : ''));
    ropes.append(b);
  }
  for (const [k, n, t] of [['_learned', 'Öğrenilmiş model', 'lif simülasyonundan eğitilmiş malzeme'], ['', 'Klasik model', 'elle yazılmış, ürüne ayarlı kuvvet eğrisi']]) {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.v = k; b.textContent = n; b.title = t;
    b.onclick = () => set(base() + k);
    law.append(b);
  }
  const sync = () => {
    const off = sel.style.display === 'none';
    ropes.style.display = off ? 'none' : '';
    law.style.display = off || oneLaw() || !has('nylon_learned') ? 'none' : '';
    for (const b of Array.from(ropes.children) as HTMLElement[]) b.setAttribute('aria-pressed', String(b.dataset.v === base()));
    for (const b of Array.from(law.children) as HTMLElement[]) b.setAttribute('aria-pressed', String((b.dataset.v !== '') === learned()));
  };
  mirrors.push(sync); sync();
}

export interface Label { key: string; name: string; icon: string }

/** The scene picker: labels hanging on a rope across the bottom of the screen. The rope is a small
 *  chain of its own (position-based); the picked label is a weight on it. It rests when still. */
export function ropeRail(labels: Label[], picked: (key: string) => void) {
  const host = document.createElement('nav'), box = document.createElement('div'), cv = document.createElement('canvas');
  host.id = 'rail'; host.setAttribute('aria-label', 'Sahneler'); box.className = 'in';
  box.append(cv); host.append(box); document.body.append(host);
  const g = cv.getContext('2d')!, M = labels.length, TOP = 13, SAG = 17, H = 60, PER = 4;
  let W = 0, n = 0, seg = 0, gap = 0, cur = 0, still = 0, running = false;
  let x = new Float64Array(), y = x, px = x, py = x, w = x;
  const at = new Int32Array(M), tilt = new Float64Array(M), spin = new Float64Array(M);
  const tags = labels.map((l, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.innerHTML = `<svg viewBox="0 0 44 32" aria-hidden="true">${l.icon}</svg><span>${l.name}</span>`;
    b.onclick = () => { picked(l.key); };
    b.onpointerenter = (e) => { if (e.pointerType === 'mouse') { spin[i] += (e.offsetX < b.offsetWidth / 2 ? -1 : 1) * 1.6; wake(); } };
    box.append(b);
    return b;
  });
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

  function masses() { w.fill(1); w[0] = w[n - 1] = 0; for (let i = 0; i < M; i++) w[at[i]] = i === cur ? 0.015 : 0.8; }
  let shown = false;
  function layout() {
    if (!shown) return;
    W = Math.max(innerWidth, M * 82); gap = W / M;
    box.style.width = `${W}px`;
    n = M * PER + 1;
    [x, y, px, py, w] = [0, 0, 0, 0, 0].map(() => new Float64Array(n));
    seg = (W + (2 * SAG * SAG) / W) / (n - 1);
    for (let k = 0; k < n; k++) { px[k] = x[k] = (k / (n - 1)) * W; py[k] = y[k] = TOP; }
    for (let i = 0; i < M; i++) at[i] = i * PER + PER / 2;
    const r = Math.min(devicePixelRatio, 2);
    cv.width = W * r; cv.height = H * r; cv.style.width = `${W}px`; cv.style.height = `${H}px`;
    g.setTransform(r, 0, 0, r, 0, 0);
    for (const b of tags) b.style.width = `${Math.min(gap - 10, 104)}px`;
    masses();
    for (let i = 0; i < 400; i++) step(1 / 120, 0.9);          // starts at rest
    draw(); wake();
  }
  function step(h: number, keep: number) {
    let most = 0;
    for (let k = 1; k < n - 1; k++) {
      const vx = (x[k] - px[k]) * keep, vy = (y[k] - py[k]) * keep;
      most = Math.max(most, Math.abs(vx), Math.abs(vy));
      px[k] = x[k]; py[k] = y[k];
      x[k] += vx; y[k] += vy + 1500 * h * h;
    }
    for (let it = 0; it < 30; it++) for (let j = 0; j < n - 1; j++) {
      const k = it % 2 ? n - 2 - j : j, dx = x[k + 1] - x[k], dy = y[k + 1] - y[k], l = Math.hypot(dx, dy), s = w[k] + w[k + 1];
      if (l <= seg || s === 0) continue;
      const c = (l - seg) / (l * s);
      x[k] += w[k] * c * dx; y[k] += w[k] * c * dy; x[k + 1] -= w[k + 1] * c * dx; y[k + 1] -= w[k + 1] * c * dy;
    }
    // no point further from an end than the rope between them: keeps the heavy label from stretching it
    for (let k = 1; k < n - 1; k++) for (const e of [0, n - 1]) {
      const L = Math.abs(k - e) * seg, dx = x[k] - x[e], dy = y[k] - y[e], l = Math.hypot(dx, dy);
      if (l > L) { x[k] = x[e] + (dx * L) / l; y[k] = y[e] + (dy * L) / l; }
    }
    for (let i = 0; i < M; i++) {
      spin[i] += (-60 * tilt[i] - 2.2 * spin[i]) * h; tilt[i] += spin[i] * h;
      most = Math.max(most, Math.abs(spin[i]) * 0.3);
    }
    return most;
  }
  function draw() {
    g.clearRect(0, 0, W, H);
    g.lineJoin = g.lineCap = 'round';
    const path = () => { g.beginPath(); g.moveTo(x[0], y[0]); for (let k = 1; k < n; k++) g.lineTo(x[k], y[k]); g.stroke(); };
    g.strokeStyle = '#0b1417'; g.lineWidth = 11; path();
    g.strokeStyle = '#dfe3e0'; g.lineWidth = 8.5; path();
    // the lay: slanted strokes across the rope, every third a blue marker yarn like the nylon's
    let c = 0;
    const per = Math.max(Math.round(seg / 5), 1);
    for (let k = 0; k < n - 1; k++) for (let q = 0; q < per; q++) {
      const f = q / per, dx = x[k + 1] - x[k], dy = y[k + 1] - y[k], l = Math.hypot(dx, dy) || 1, ux = dx / l, uy = dy / l;
      const cx = x[k] + dx * f, cy = y[k] + dy * f, a = 3.4, b = 3.6;
      const blue = c++ % 6 === 0;
      g.strokeStyle = blue ? '#2f6fc4' : '#8e9896'; g.lineWidth = blue ? 2.6 : 1;
      g.beginPath(); g.moveTo(cx - ux * a + uy * b, cy - uy * a - ux * b); g.lineTo(cx + ux * a - uy * b, cy + uy * a + ux * b); g.stroke();
    }
    for (let i = 0; i < M; i++) {
      const k = at[i];
      tags[i].style.transform = `translate(${x[k] - tags[i].offsetWidth / 2}px, ${y[k] - 3}px) rotate(${tilt[i]}rad)`;
    }
  }
  function frame() {
    const m = Math.max(step(1 / 120, 0.985), step(1 / 120, 0.985));
    draw();
    still = m < 0.03 ? still + 1 : 0;
    if (still < 20) requestAnimationFrame(frame); else running = false;
  }
  function wake() {
    still = 0;
    if (calm) { for (let i = 0; i < 300; i++) step(1 / 120, 0.9); tilt.fill(0); spin.fill(0); draw(); return; }
    if (!running) { running = true; requestAnimationFrame(frame); }
  }
  addEventListener('resize', layout);
  host.style.display = 'none';
  return {
    show(on: boolean) {
      if (on === shown) return;
      shown = on; host.style.display = on ? '' : 'none';
      document.body.classList.toggle('rails', on);
      layout();
    },
    pick(key: string) {
      const i = labels.findIndex((l) => l.key === key);
      if (i < 0) return;
      tags.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
      if (i !== cur) { cur = i; masses(); spin[i] += i % 2 ? 1.2 : -1.2; }
      if (W > innerWidth) tags[i].scrollIntoView({ block: 'nearest', inline: 'center' });
      wake();
    },
  };
}
