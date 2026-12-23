// The interface's parts: the scene picker (a menu), choices shown as rows of buttons, load
// bars. The <select> elements stay the state (scripts and the scenes read and set them); the
// buttons only mirror them.

export const num = (v: number, d = 1) => v.toFixed(d);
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
  ropes.setAttribute('role', 'group'); ropes.setAttribute('aria-label', 'Rope'); law.setAttribute('role', 'group'); law.setAttribute('aria-label', 'Material model');
  sel.classList.add('src'); sel.after(ropes, law);
  const has = (v: string) => Array.from(sel.options).some((o) => o.value === v);
  const set = (v: string) => { if (has(v) && v !== sel.value) { sel.value = v; sel.dispatchEvent(new Event('change')); syncChips(); } };
  const base = () => sel.value.replace(/_learned$/, ''), learned = () => sel.value.endsWith('_learned');
  for (const [k, n] of [['nylon', 'Nylon'], ['polyester', 'Polyester'], ['steel', 'Steel'], ['shockcord', 'Shock cord']]) {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.v = k; b.innerHTML = `<span class="sw sw-${k}"></span>${n}`;
    b.onclick = () => set(k + (learned() ? '_learned' : ''));
    ropes.append(b);
  }
  for (const [k, n, t] of [['_learned', 'Learned model', 'material trained on the fibre simulation'], ['', 'Classic model', 'a force curve written by hand and fitted to the product']]) {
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

/** The scene picker: a button with the scene one is at, and the list of all under it. */
export function sceneMenu(labels: Label[], picked: (key: string) => void) {
  const host = document.createElement('div'), btn = document.createElement('button'), list = document.createElement('div');
  host.id = 'scenes';
  btn.type = 'button'; btn.className = 'now'; btn.setAttribute('aria-haspopup', 'listbox');
  list.setAttribute('role', 'listbox'); list.setAttribute('aria-label', 'Scenes');
  host.append(btn, list); document.body.append(host);
  const face = (l: Label) => `<svg viewBox="0 0 44 32" aria-hidden="true">${l.icon}</svg><span>${l.name}</span>`;
  const open = (on: boolean) => { list.hidden = !on; btn.setAttribute('aria-expanded', String(on)); };
  const items = labels.map((l) => {
    const b = document.createElement('button');
    b.type = 'button'; b.setAttribute('role', 'option'); b.innerHTML = face(l);
    b.onclick = () => { open(false); btn.focus(); picked(l.key); };
    list.append(b);
    return b;
  });
  let cur = 0;
  btn.onclick = () => { open(list.hidden); if (!list.hidden) items[cur].focus(); };
  host.onkeydown = (e) => {
    if (e.key === 'Escape' && !list.hidden) { open(false); btn.focus(); return; }
    const by = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0;
    if (!by) return;
    e.preventDefault();
    if (list.hidden) { open(true); items[cur].focus(); return; }
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    items[(at + by + items.length) % items.length].focus();
  };
  // a click anywhere else closes it; `true`: the scene's canvas may stop the event
  addEventListener('pointerdown', (e) => { if (!host.contains(e.target as Node)) open(false); }, true);
  host.addEventListener('focusout', (e) => { if (e.relatedTarget && !host.contains(e.relatedTarget as Node)) open(false); });
  open(false); host.hidden = true;
  return {
    show(on: boolean) { host.hidden = !on; open(false); document.body.classList.toggle('lab', on); },
    pick(key: string) {
      const i = labels.findIndex((l) => l.key === key);
      if (i < 0) return;
      cur = i; btn.innerHTML = face(labels[i]);
      items.forEach((b, j) => b.setAttribute('aria-selected', String(i === j)));
    },
  };
}
