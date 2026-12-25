// The page. A recipe is the one thing it keeps: sliders, the hand on the face, undo and the
// portraits all read it and write it, and Python turns it into a shape.
import { Stage, Sitter, Plan } from '/stage.js';

const $ = (id) => document.getElementById(id);
const make = (tag, set = {}, ...kids) => { const e = Object.assign(document.createElement(tag), set); e.append(...kids); return e; };
const KIND = { f4: Float32Array, u4: Uint32Array, u1: Uint8Array };
const LOCK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path class="bow" d="M5 7V5a3 3 0 0 1 6 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/><rect x="3" y="7" width="10" height="7" rx="1.5" fill="currentColor"/></svg>';
const SAY = {
  rugged: 'Ruggedness', softness: 'Softness', cartoon: 'Style', uneven: 'Unevenness', eye_open: 'Opening', eye_round: 'Shape', lid_heavy: 'Upper lid', eye_bags: 'Bags', nose_out: 'Projection', nose_hump: 'Line',
  cheekbone_out: 'Cheekbones', cheek_full: 'Fullness', cheek_fold: 'Smile lines', mouth_out: 'Forward', mouth_height: 'Place', cupid_bow: 'Upper lip line', mouth_corners: 'Corners', overbite: 'Bite',
  jaw_drop: 'Corner', jaw_edge: 'Edge', chin_out: 'Chin forward', chin_cleft: 'Cleft', ear_out: 'Stand off', ear_point: 'Tip', neck_apple: 'Adam’s apple', brow_ridge: 'Ridge',
  skin: 'Tone', head: 'Head size', legs: 'Leg length', girth: 'Girth', cap: 'Hat colour', hair: 'Hair colour', iris: 'Eyes', haircut: 'Hair', brows: 'Eyebrows', brow_thick: 'Thickness', brow_spacing: 'Gap',
  over: 'Over it', bottom: 'Legs', shoes: 'Feet', sweater: 'Colour of the top', coat: 'Colour of what goes over it', trousers: 'Colour of the legs', boots: 'Colour of the shoes', limbs: 'Arms and legs',
};
const ALONE = { brow: 'brow', eyes: 'eye', nose: 'nose', cheeks: 'cheek', mouth: 'mouth', jaw: 'jaw', ears: 'ear', neck: 'neck' };
const WORN_COLOURS = { hat: 'cap', haircut: 'hair', glasses: 'frames', top: 'sweater', over: 'coat', bottom: 'trousers', shoes: 'boots' };           // each shelf's colour sits under it
const TOO_FAR = 'This face goes further than the skin can follow';

let begin, stage, recipe, key = null, tab = 'nose', bare = false, plans = {}, reach = {}, touch = {}, controls = {}, rows = {}, pulling = null, nine = null;
let past = [], at = -1, portraits = [];
let talk = null, thinking = null, named = false;              // what was last said of them; a question on its way; whether their name was typed
const queue = [];

// --- talking to Python ---------------------------------------------------------------------------

class No extends Error { constructor(answer, status) { super(answer.error || 'Something went wrong.'); this.answer = answer; this.status = status; } }

async function ask(what, about = {}) {
  let r;
  try { r = await fetch('/' + what, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(about) }); }
  catch (e) { stopped(); throw e; }
  if (!r.ok) throw new No(await r.json(), r.status);
  if (r.headers.get('Content-Type').startsWith('application/json')) return r.json();
  const all = await r.arrayBuffer(), size = new DataView(all).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(all, 4, size)));
  const out = { head };
  for (const [name, [kind, from, n]] of Object.entries(head.arrays)) out[name] = new KIND[kind](all, 4 + size + from, n);
  return out;
}

let waiting = false;
function stopped() {
  if (waiting) return;
  waiting = true; $('stopped').hidden = false;
  const again = setInterval(async () => {
    try { const r = await fetch('/building'); if (r.ok) { clearInterval(again); waiting = false; $('stopped').hidden = true; shape(); } } catch { /* not yet */ }
  }, 1500);
}

let noticing;
function tell(text, buttons = [], seconds = 0) {
  clearTimeout(noticing);
  const box = $('notice'); box.replaceChildren();
  box.hidden = !text; if (!text) return;
  box.append(make('span', { textContent: text }));
  for (const [label, act] of buttons) box.append(make('button', { textContent: label, onclick: () => { tell(); act(); } }));
  if (seconds) noticing = setTimeout(() => tell(), seconds * 1000);
}
const trouble = (e) => { if (e instanceof No) tell(e.message, [['OK', () => {}]]); else console.error(e); };

// --- the recipe -------------------------------------------------------------------------------------

const table = (n) => (['body', 'skin'].includes(controls[n]?.group) ? controls[n].group : 'face');
const value = (n) => recipe[table(n)][n] ?? controls[n].rest;
const colour = (n) => recipe.colours[n] ?? begin.colours[n];
const worn = (kind) => recipe.wears[kind] ?? begin.wears[kind];
const dress = () => stage.sitter?.plan.dress;                 // the combination on the stage: whoever shares it shares a mesh
const locked = (n) => recipe.locked.includes(n);
function put(n, v) { const c = controls[n], t = recipe[table(n)]; if (Math.abs(v - c.rest) < 1e-6) delete t[n]; else t[n] = Math.round(v * 1e4) / 1e4; }
const light = (hex) => [1, 3, 5].map((k) => (parseInt(hex.slice(k, k + 2), 16) / 255) ** 2.2);

const remember = (k, v) => { try { localStorage.setItem(k, v); } catch { /* a private window keeps nothing */ } };
const forget = (k) => { try { localStorage.removeItem(k); } catch { /* nor has it anything to forget */ } };
const remembered = (k) => { try { return localStorage.getItem(k); } catch { return null; } };

function keep() {                    // one step of undo
  const now = JSON.stringify({ recipe, key, talk });
  if (past[at] !== now) { past = past.slice(Math.max(0, at - 199), at + 1); past.push(now); at = past.length - 1; remember('creator', now); check(); }
  marks(); if (inShop(tab)) tryOn().catch(trouble);
}
function go(step) {
  if (!past[at + step] || pulling) return;
  hush(); at += step; ({ recipe, key, talk = null } = JSON.parse(past[at])); remember('creator', past[at]);
  tell(); fill(); told(); shape(); check(); if (inShop(tab)) tryOn().catch(trouble);
}
function become(next, whose = null, words = null) { hush(); recipe = structuredClone(next); key = whose; talk = words; named = false; tell(); fill(); told(); shape(); keep(); }
async function ease() { try { become((await ask('ease', { recipe })).recipe, key, talk); } catch (e) { trouble(e); } }

let checking = 0;
async function check() {
  const mine = ++checking;
  try {
    const { faults } = await ask('check', { recipe });
    if (mine !== checking || pulling) return;
    if (faults.length) tell(TOO_FAR + ': ' + faults[0].replace(/ at ring .*/, '') + '.', [['Ease it back', ease]]);
    else if ($('notice').textContent.startsWith(TOO_FAR)) tell();
  } catch (e) { if (e instanceof No) trouble(e); }
}

// --- the shape ------------------------------------------------------------------------------------------

function plan(dress) { return plans[dress] ||= ask('plan', { dress }).then((a) => new Plan({ dress, made: a.head.made, points: a.head.points, groups: a.head.groups }, a)); }
function felt(dress) {
  return reach[dress] ||= ask('reach', { dress }).then((a) => {
    const n = a.felt.length / a.head.names.length;
    return touch[dress] = Object.fromEntries(a.head.names.map((name, i) => { const f = a.felt.subarray(i * n, i * n + n); return [name, { f, own: (0.03 / Math.max(0.03, f.reduce((s, x) => s + x, 0) / n / 255)) ** 0.8 }]; }));
  });
}

/** What was sent of one person, out of several. */
const theirs = (a, i = '') => Object.fromEntries(['points', 'still', 'marks', 'paint', 'blink'].map((k) => [k, a[k + i]]));
async function seat(a) {
  const p = await plan(a.head.dress);
  if (stage.sitter?.plan !== p) { const old = stage.sitter, s = new Sitter(stage, p); s.give(theirs(a), a.head.spots, true); stage.sitter = s; old?.drop(); felt(p.dress).catch(trouble); }
  else stage.sitter.give(theirs(a), a.head.spots);
  stage.iris = light(colour('iris')); stage.stripe = light(colour('sweater'));
}

let asking = false, wanted = false, feeling = '';
/** A face put on to see how it suits them. It is a way of looking, like clay, and no part of who they are. */
function feels(how, now = true) {
  if (how === feeling) return;
  feeling = how; for (const b of $('feelings').children) b.setAttribute('aria-pressed', b.dataset.feeling === how);
  if (now) shape();
}
async function shape() {
  wanted = true; if (asking) return;
  asking = true;
  try {
    while (wanted) {
      wanted = false;
      const a = await ask('shape', { recipe, bare, feeling });
      if (!pulling?.moved) await seat(a);
    }
  } catch (e) { trouble(e); } finally { asking = false; }
}

// --- sliders ---------------------------------------------------------------------------------------------

function label(n) {
  if (SAY[n]) return SAY[n];
  const c = controls[n]; let words = n;
  if (c?.group === 'askew') words = n.replace('_crook', '');
  else if (c && ALONE[c.group] && n.startsWith(ALONE[c.group] + '_')) words = n.slice(ALONE[c.group].length + 1);
  words = words.replaceAll('_', ' ');
  return words[0].toUpperCase() + words.slice(1);
}
/** "Nose: projection, tip angle. Mouth: forward" */
function called(names) {
  const by = {}; for (const n of names) (by[controls[n].group] ||= []).push(label(n).toLowerCase());
  return Object.entries(by).map(([g, l]) => g[0].toUpperCase() + g.slice(1) + ': ' + l.join(', ')).join('. ');
}
const shown = (n, v) => (n === 'age' ? String(Math.round(v)) : table(n) === 'body' ? Math.round(v * 100) + '%' : (v > 0 && controls[n].low < 0 ? '+' : '') + Math.round(v * 100));

function locker(n) {
  const b = make('button', { className: 'lock', innerHTML: LOCK, onclick: () => { recipe.locked = locked(n) ? recipe.locked.filter((o) => o !== n) : [...recipe.locked, n]; refresh(n); keep(); } });
  b.dataset.what = label(n).toLowerCase(); return b;
}
function slider(n) {
  const c = controls[n], id = 's-' + n;
  const input = make('input', { type: 'range', id, min: c.low, max: c.high, step: n === 'age' ? 1 : 0.01 });
  const back = make('button', { className: 'value', title: 'Back to ordinary', onclick: () => { if (!locked(n)) { put(n, c.rest); refresh(n); shape(); keep(); } } });
  const row = make('div', { className: 'row' }, make('label', { htmlFor: id, textContent: label(n) }), input, back, locker(n), make('span', { className: 'less', textContent: c.less }), make('span', { className: 'more', textContent: c.more }));
  input.oninput = () => { put(n, +input.value); refresh(n); shape(); };
  input.onchange = keep;
  input.onpointerdown = () => glow(null);
  if (table(n) === 'face' && !begin.broad.includes(n)) {
    row.onpointerenter = (e) => { if (!e.buttons) glow(n); }; row.onpointerleave = () => glow(null);
    input.onfocus = () => { if (input.matches(':focus-visible')) glow(n); }; input.onblur = () => glow(null);
  }
  rows[n] = { row, input, back };
  return row;
}
/** Light up the part of the face a control reaches. */
async function glow(n) {
  glow.want = n;
  try { const f = n && await felt(dress()); if (glow.want === n) stage.sitter?.light(f ? f[n].f : null, 0.75); } catch (e) { if (e instanceof No) trouble(e); }
}
function refresh(n) {
  const r = rows[n]; if (!r) return;
  const shut = locked(n);
  if (r.input) {
    const c = controls[n], v = value(n), part = (x) => (100 * (x - c.low) / (c.high - c.low)) + '%';
    r.input.value = v; r.input.disabled = shut; r.back.textContent = shown(n, v); r.back.classList.toggle('moved', Math.abs(v - c.rest) > 1e-6);
    r.row.style.setProperty('--rest', part(c.rest)); r.row.style.setProperty('--a', part(Math.min(v, c.rest))); r.row.style.setProperty('--b', part(Math.max(v, c.rest)));
  } else r.show();
  const b = r.row.querySelector('.lock'); b.setAttribute('aria-pressed', shut); b.title = shut ? 'Locked: nothing will change this. Unlock' : 'Lock, so that nothing changes this';
  b.setAttribute('aria-label', (shut ? 'Unlock ' : 'Lock ') + b.dataset.what); r.row.classList.toggle('locked', shut);
}
function colourRow(n) {
  const input = make('input', { type: 'color', id: 's-' + n }), some = make('div', { className: 'swatches' });
  const pick = (hex, done) => { if (locked(n)) return; if (hex === begin.colours[n]) delete recipe.colours[n]; else recipe.colours[n] = hex; refresh(n); shape(); if (done) keep(); };
  for (const hex of begin.swatches[n]) { const b = make('button', { title: hex, onclick: () => pick(hex, true) }); b.setAttribute('aria-label', label(n) + ' ' + hex); b.style.background = hex; b.dataset.hex = hex; some.append(b); }
  input.oninput = () => pick(input.value); input.onchange = keep;
  const row = make('div', { className: 'row colour' }, make('label', { htmlFor: 's-' + n, textContent: label(n) }), input, locker(n), some);
  rows[n] = { row, show: () => { input.value = colour(n); input.disabled = locked(n); for (const b of some.children) b.setAttribute('aria-pressed', b.dataset.hex === colour(n)); } };
  return row;
}
/** One shelf: this person in each thing on it. The pictures come from tryOn. */
function shelfRow(kind) {
  const all = make('div', { className: 'shelf' });
  for (const [name, say] of Object.entries(begin.shelf[kind])) {
    const b = make('button', { onclick: () => { if (locked(kind)) return; wear(kind, name); } }, make('canvas', { width: 116, height: kind === 'brows' || kind === 'glasses' ? 76 : begin.clothes.includes(kind) && kind !== 'shoes' ? 150 : 116 }), make('span', { textContent: say }));
    b.dataset.name = name; all.append(b);
  }
  if (all.children.length === 6) all.classList.add('six');          // rather than one alone on a second row
  const row = make('div', { className: 'row worn' }, make('b', { textContent: label(kind) }), locker(kind), all);
  row.setAttribute('role', 'group'); row.setAttribute('aria-label', label(kind));
  rows[kind] = { row, all, show: () => { for (const b of all.children) { b.setAttribute('aria-pressed', b.dataset.name === worn(kind)); b.disabled = locked(kind) && b.dataset.name !== worn(kind); } } };
  return row;
}
function wear(kind, name) {
  if (name === begin.wears[kind]) delete recipe.wears[kind]; else recipe.wears[kind] = name;
  if (bare && !begin.clothes.includes(kind)) { bare = false; $('bare').setAttribute('aria-pressed', false); }
  refresh(kind); shape(); keep();
}
/** Draw whoever it is in everything on the shelves, once they have stopped changing. */
const inShop = (t) => t === 'wears' || t === 'clothes';
const FIRST = { haircut: { hat: 'none' }, top: { over: 'none' }, bottom: { over: 'none' } };        // taken off, to see what is under it
async function tryOn() {
  const from = tab;
  const mine = tryOn.turn = (tryOn.turn || 0) + 1, still = () => mine === tryOn.turn && tab === from && !nine;
  const now = JSON.stringify({ ...recipe, name: '', locked: [] });
  if (now === tryOn.drawn) return;
  await new Promise((r) => setTimeout(r, 220));
  const them = Object.keys(begin.shelf).flatMap((kind) => [...rows[kind]?.all.children || []].map((b) => ({ kind, small: b.firstChild, recipe: { ...recipe, wears: { ...recipe.wears, [kind]: b.dataset.name, ...FIRST[kind] } } })));
  for (let i = 0; i < them.length && still(); i += 8) {
    const some = them.slice(i, i + 8), a = await ask('seat', { recipes: some.map((t) => t.recipe) });
    for (const [k, t] of some.entries()) {
      const s = await seated(a, k, t.recipe);
      queue.push(() => { const done = !still() || stage.portrait(s, t.small, t.kind === 'brows' || t.kind === 'glasses' ? { view: 'eyes', far: 1.25, yaw: 0.35 } : begin.clothes.includes(t.kind) ? { view: t.kind, yaw: t.kind === 'shoes' ? 0.7 : 0.35 } : { view: t.kind === 'beard' ? 'face' : 'wears', far: t.kind === 'hat' ? 0.84 : 0.78, yaw: t.kind === 'haircut' ? 1.0 : 0.6 }); if (done) s.drop(); return done; });
    }
  }
  if (still()) tryOn.drawn = now;
}
const tint = (s, r) => { s.iris = light(r.colours.iris ?? begin.colours.iris); s.stripe = light(r.colours.sweater ?? begin.colours.sweater); };
async function seated(a, k, r) {
  const s = new Sitter(stage, await plan(a.head.dress[k]));
  s.give(theirs(a, k), a.head.spots[k], true); tint(s, r);
  return s;
}

const inWears = (clothes) => Object.keys(begin.shelf).filter((kind) => begin.clothes.includes(kind) === clothes).flatMap((kind) => (WORN_COLOURS[kind] ? [kind, WORN_COLOURS[kind]] : [kind]));
const inTab = (t) => (t === 'body' ? begin.body.map((c) => c.name) : t === 'skin' ? ['skin', ...begin.skin.map((c) => c.name)] : inShop(t) ? inWears(t === 'clothes') : t === 'colours' ? Object.keys(begin.colours).filter((n) => n !== 'skin' && !Object.values(WORN_COLOURS).includes(n)) : begin.controls.filter((c) => c.group === t).map((c) => c.name));
const tabs = () => [...begin.groups, 'skin', 'wears', 'clothes', 'body', 'colours'];
function open(t, look = true) {
  tab = t; glow(null);
  for (const n of Object.keys(rows)) if (!begin.broad.includes(n)) delete rows[n];
  const all = make('button', { className: 'all', onclick: () => { const mine = inTab(t), shut = mine.every(locked); recipe.locked = shut ? recipe.locked.filter((n) => !mine.includes(n)) : [...new Set([...recipe.locked, ...mine])]; mine.forEach(refresh); keep(); } });
  $('fine').replaceChildren(...inTab(t).map((n) => (n in begin.shelf ? shelfRow(n) : n in begin.colours ? colourRow(n) : slider(n))), all);
  inTab(t).forEach(refresh); $('fine').setAttribute('aria-labelledby', 'tab-' + t); $('fine').scrollTop = 0;
  for (const b of $('tabs').children) { const on = b.dataset.tab === t; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; }
  if (look && !nine) { stage.view(t === 'body' || t === 'clothes' || (t === 'colours' && stage.eye.view === 'figure') ? 'figure' : t); if (t === 'ears') stage.turnTo(1.15); facing(); }
  tryOn.drawn = null; if (inShop(t)) tryOn().catch(trouble);
  marks();
}
function marks() {
  for (const b of $('tabs').children) {
    const mine = inTab(b.dataset.tab);
    b.classList.toggle('moved', mine.some((n) => n in recipe.face || n in recipe.body || n in recipe.skin || n in recipe.wears || n in recipe.colours)); b.classList.toggle('shut', mine.every(locked));
  }
  const all = $('fine').querySelector('.all'); if (all) all.textContent = inTab(tab).every(locked) ? 'Unlock all of these' : 'Lock all of these';
  $('undo').disabled = at <= 0; $('redo').disabled = at >= past.length - 1;
  const mine = portraits.find((p) => p.key && p.key === key), same = mine && JSON.stringify(sorted(mine.recipe)) === JSON.stringify(sorted(recipe));
  $('saved').textContent = same ? 'Saved' : mine ? 'Changed since it was saved' : 'Not saved yet';
  for (const p of portraits) p.button.setAttribute('aria-current', p === mine);
}
const sorted = (v) => (v && typeof v === 'object' ? (Array.isArray(v) ? [...v].sort() : Object.entries(v).map(([k, x]) => [k, sorted(x)]).sort(([a], [b]) => (a < b ? -1 : 1))) : v);
function fill() { $('name').value = recipe.name; Object.keys(rows).forEach(refresh); marks(); }

// --- the hand on the face ------------------------------------------------------------------------------------

/** The control a point of the face belongs to most: how much it is felt there, against how far it is felt elsewhere. */
function belongs(point) {
  let best = null, most = 0.12;
  for (const [n, { f, own }] of Object.entries(touch[dress()] || {})) if (controls[n].group !== 'askew' && f[point] / 255 * own > most) { most = f[point] / 255 * own; best = n; }
  return best;
}
async function haul() {               // one request at a time, always for where the hand is now
  const p = pulling; if (!p || p.busy) return;
  p.busy = true;
  try {
    while (pulling === p && p.fresh) {
      p.fresh = false;
      const last = p.done, a = await ask('pull', { recipe, bare, point: p.point, to: p.to, facing: p.facing, turns: last ? 2 : 1 }), moved = a.head.moved;
      if (!moved.length) { tell('Everything that moves this is locked.', [], 4); break; }
      const still = JSON.stringify(a.head.recipe.face) === JSON.stringify(recipe.face);
      recipe = { ...a.head.recipe, name: recipe.name };
      await seat(a);
      if (!p.shown) { p.shown = true; const g = controls[moved[0]].group; if (g !== tab) open(g, false); }
      for (const n of moved) { refresh(n); rows[n]?.row.classList.add('pulled'); }
      $('holding').hidden = last; $('holding').textContent = called(moved);
      if (!still && a.head.off > 0.0004 && !last) p.fresh = true;           // not there yet: another turn from here
    }
  } catch (e) { trouble(e); } finally {
    p.busy = false;
    if (p.done && !p.fresh && pulling === p) { pulling = null; $('holding').hidden = true; Object.values(rows).forEach((r) => r.row.classList.remove('pulled')); stage.quick = 11; stage.looking = null; keep(); }
    else if (p.fresh) haul();
  }
}

function hands(canvas) {
  let turning = null, over = null;
  const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b) => a.map((v, i) => v + b[i]);
  const cell = (e) => { const r = canvas.getBoundingClientRect(), h = r.height - stage.left, c = Math.floor((e.clientX - r.left) / r.width * 3), w = Math.floor((e.clientY - r.top) / h * 3); return w < 3 && c < 3 && c >= 0 && w >= 0 ? w * 3 + c : -1; };
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.onpointerdown = (e) => {
    if (pulling) return;
    canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true });
    const from = { x: e.clientX, y: e.clientY };
    if (nine) { turning = { ...from, yaw: stage.want.yaw, pitch: stage.want.pitch, cell: cell(e) }; return; }
    const hit = e.button === 0 && !e.shiftKey ? stage.under(e.clientX, e.clientY) : null;
    if (hit?.point != null) {
      const between = stage.sitter.spots.between, where = feeling ? [0, 1, 2].map((q) => stage.sitter.still[hit.point * 3 + q]) : hit.where;      // what is shaped is the face at rest
      pulling = { point: hit.point, rel: sub(where, between), slip: sub(where, stage.onGlass(e.clientX, e.clientY, where)), from, facing: stage.cam.f.map((v) => -v) };
      canvas.classList.add('holding');
    } else turning = { ...from, yaw: stage.want.yaw, pitch: stage.want.pitch };
  };
  canvas.onpointermove = (e) => {
    if (turning) {
      const dx = e.clientX - turning.x, dy = e.clientY - turning.y; if (Math.hypot(dx, dy) > 4) turning.moved = true;
      if (turning.moved) { stage.want.yaw = turning.yaw + dx * 0.0085; stage.want.pitch = Math.max(-0.7, Math.min(1.1, turning.pitch + dy * 0.006)); facing(); }
      return;
    }
    if (pulling) {
      const p = pulling; if (p.done || (!p.moved && Math.hypot(e.clientX - p.from.x, e.clientY - p.from.y) < 4)) return;
      if (!p.moved) { p.moved = true; feels('', false); stage.quick = 20; glow(null); $('hint').hidden = true; remember('creator-hint', '1'); }
      const between = stage.sitter.spots.between, there = add(stage.onGlass(e.clientX, e.clientY, add(between, p.rel)), p.slip);
      p.to = sub(there, between); p.fresh = true; stage.looking = there;
      const r = $('stage').getBoundingClientRect(), box = $('holding'); box.style.left = e.clientX - r.left + 18 + 'px'; box.style.top = e.clientY - r.top + 14 + 'px';
      haul(); return;
    }
    if (nine) { stage.over = cell(e); canvas.classList.toggle('over', stage.over >= 0); return; }
    over ||= requestAnimationFrame(() => {
      over = null; if (pulling || turning || nine || !stage.sitter?.spots) return;
      canvas.classList.toggle('over', stage.under(e.clientX, e.clientY)?.point != null);
      stage.looking = stage.onGlass(e.clientX, e.clientY, add(stage.sitter.spots.between, [0, 0.5, 0]));
    });
  };
  const up = () => {
    canvas.classList.remove('holding');
    const was = turning, p = pulling; turning = null;
    if (was && nine && !was.moved && was.cell >= 0) choose(was.cell);
    if (!p || p.done) return;
    if (p.moved) { p.done = p.fresh = true; haul(); return; }
    pulling = null; const n = belongs(p.point);         // a tap opens the sliders for that part
    if (n) { open(controls[n].group, false); rows[n].row.scrollIntoView({ block: 'nearest' }); rows[n].input.focus({ preventScroll: true }); glow(n); setTimeout(() => glow(null), 900); }
  };
  canvas.onpointerup = up; canvas.onpointercancel = up;
  canvas.onpointerleave = () => { if (!pulling) stage.looking = null; stage.over = -1; };
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); stage.want.far = Math.max(0.45, Math.min(2.2, stage.want.far * Math.exp(e.deltaY * 0.0011))); }, { passive: false });
  canvas.onkeydown = (e) => { const d = { ArrowLeft: [-0.2, 0], ArrowRight: [0.2, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12] }[e.key]; if (d) { e.preventDefault(); stage.want.yaw += d[0]; stage.want.pitch = Math.max(-0.7, Math.min(1.1, stage.want.pitch + d[1])); facing(); } };
}
function facing() {
  const figure = stage.eye.view === 'figure', side = Math.abs(Math.sin(stage.want.yaw)) > 0.98;
  for (const b of document.querySelectorAll('[data-view]')) b.setAttribute('aria-pressed', b.dataset.view === (figure ? 'figure' : side ? 'profile' : 'face'));
}

// --- others ------------------------------------------------------------------------------------------------------

const seed = () => Math.floor(Math.random() * 1e8);
async function family() {
  tell(); $('family').hidden = false; $('looks').hidden = $('people').hidden = $('hint').hidden = true; $('family').setAttribute('aria-busy', 'true');
  const mine = nine ||= { people: [], recipes: [] }; $('panel').inert = true; document.querySelector('header').hidden = true; size();
  try {
    const a = await ask('like', { recipe, bare, wild: +$('wild').value, seed: seed() }), p = await plan(a.head.dress);
    if (nine !== mine) return;
    a.head.recipes.forEach((r, i) => { const s = mine.people[i] ||= new Sitter(stage, p); s.give(theirs(a, i), a.head.spots[i]); tint(s, r); });
    mine.recipes = a.head.recipes; stage.nine = mine.people;
  } catch (e) { leave(); trouble(e); } finally { $('family').removeAttribute('aria-busy'); }
}
function leave() { const old = nine; nine = null; stage.nine = []; stage.over = -1; old?.people.forEach((s) => s.drop()); $('family').hidden = true; $('panel').inert = $('looks').hidden = $('people').hidden = document.querySelector('header').hidden = false; $('view').classList.remove('over'); size(); }
function choose(i) { const r = nine?.recipes[i]; if (r) { leave(); become(r, key); } }

async function people() {
  const { yours, cast, broken } = await ask('people'), all = [...yours, ...cast], nav = $('people');
  nav.replaceChildren();
  portraits = all.map(({ key: k, recipe: r }, i) => {
    const small = make('canvas', { width: 132, height: 148 }), b = make('button', { onclick: () => { become(r, k); stage.view('face'); facing(); } }, small, make('span', { textContent: r.name || k }));
    if (i === yours.length && i) nav.append(make('i'));
    nav.append(b); return { key: k, recipe: r, button: b, small };
  });
  marks(); if (broken.length) tell('One of the saved recipes can’t be read. ' + broken[0], [['OK', () => {}]]);
  for (let i = 0; i < portraits.length; i += 8) {
    const some = portraits.slice(i, i + 8), a = await ask('seat', { recipes: some.map((p) => p.recipe) });
    for (const [k, p] of some.entries()) {
      const s = await seated(a, k, p.recipe);
      queue.push(() => { if (!stage.portrait(s, p.small)) return false; s.drop(); return true; });
    }
  }
}

// --- in words -------------------------------------------------------------------------------------------------------

const where = (n) => tabs().find((t) => inTab(t).includes(n));              // null for the broad ones, which are always in sight
const NOTHING = { brows: 'no eyebrows', glasses: 'no glasses', over: 'nothing over it', haircut: 'no hair' };
const PAINT = { skin: 'Skin', hair: 'Hair', iris: 'Eyes', cap: 'Hat', sweater: 'Top', coat: 'Over it', trousers: 'Legs', boots: 'Shoes', frames: 'Glasses' };

/** What was done with one control, in the words at its own two ends, and how far it went (0..1). */
function phrase(n, was) {
  if (n in begin.shelf) return [worn(n) === 'none' && NOTHING[n] || begin.shelf[n][worn(n)].toLowerCase() + ({ brows: worn(n) === 'awnings' ? ' for eyebrows' : ' eyebrows', glasses: ' glasses' }[n] || (n === 'beard' && worn(n) === 'chin' ? ' beard' : '')), 0];
  const c = controls[n], v = value(n), b = was ? was[table(n)]?.[n] ?? c.rest : c.rest, far = (x) => (x >= c.rest ? (x - c.rest) / (c.high - c.rest || 1) : (c.rest - x) / (c.rest - c.low || 1));
  if (n === 'age') return [String(Math.round(v)), 0];
  const end = (x) => { const w = x > c.rest ? c.more : c.less; return w === 'none' ? 'no ' + label(n).toLowerCase() : w; }, gist = (x) => end(x).split(', ').pop();      // "outer ends up, stern" is less stern
  if (Math.abs(v - c.rest) < 0.02) return ['no longer ' + gist(b), 0];
  return was && (v - c.rest) * (b - c.rest) > 0 && far(v) < far(b) ? ['less ' + gist(v), far(v)] : [end(v), far(v)];
}
function told(aside = '') {                       // aside: why nothing came of what was just asked
  const box = $('told'); box.replaceChildren(); box.hidden = !talk && !thinking && !aside; waitingFor();
  if (aside) box.append(make('p', { className: 'missing', textContent: aside }));
  if (thinking) { box.append(make('p', { className: 'thinking', textContent: !thinking.slow ? 'Picturing them' : thinking.effort === 'low' ? 'Still picturing them. Claude is slow to answer just now' : 'Still picturing them. More effort takes longer' })); return; }
  if (!talk) return;
  const was = talk.who === 'same' ? talk.before : null, rowsOf = {};
  box.append(make('p', { textContent: talk.said }));
  if (talk.missing) box.append(make('p', { className: 'missing', textContent: 'Not something I can make yet: ' + talk.missing.replace(/\.$/, '') + '.' }));
  if (talk.softened) box.append(make('p', { className: 'missing', textContent: 'Their face was eased back a little, to where skin can follow.' }));
  const unworn = { cap: 'hat', coat: 'over', frames: 'glasses' };
  const plainly = (n) => talk.who === 'new' && (worn(n) === 'none' || n === 'brows' && worn(n) === 'plain');          // of somebody new, what they have; not all they haven't
  const faintly = (n) => talk.who === 'new' && !!controls[n] && n !== 'age' && phrase(n)[1] < 0.12;
  for (const n of talk.chosen) if ((controls[n] || n in PAINT || n in begin.shelf) && !(unworn[n] && worn(unworn[n]) === 'none') && !(n in begin.shelf ? plainly(n) : faintly(n))) (rowsOf[n in PAINT ? 'colours' : where(n) || 'person'] ||= []).push(n);
  const list = make('dl'), text = make('div', { className: 'text' });
  text.append(...box.childNodes);
  for (const t of ['person', ...tabs()]) {
    if (!rowsOf[t]) continue;
    const dd = make('dd');
    for (const n of rowsOf[t]) {
      const b = make('button', { type: 'button', onclick: () => find(n) });
      if (n in PAINT) { b.className = 'paint'; b.style.background = colour(n); b.title = PAINT[n]; b.setAttribute('aria-label', PAINT[n] + ' ' + colour(n)); }
      else { const [text, far] = phrase(n, was); b.textContent = text; b.title = label(n); b.style.setProperty('--far', Math.round(far * 100) + '%'); }
      dd.append(b);
    }
    list.append(make('dt', { textContent: t === 'person' ? 'Age, build' : t[0].toUpperCase() + t.slice(1) }), dd);
  }
  const other = talk.who === 'new' ? 'same' : 'new', { words, before, key: had } = talk;
  text.append(list);
  box.append(text, make('div', { className: 'acts' }, make('button', { type: 'button', textContent: 'Put back', title: 'As they were before this', onclick: () => become(before, had ?? null) }),
    make('button', { type: 'button', textContent: other === 'new' ? 'Make someone new instead' : 'Change who I had instead', onclick: () => { recipe = structuredClone(before); key = had ?? null; talk = null; say(words, other); } }), talk.by ? make('p', { className: 'by', textContent: talk.by }) : ''));
}
/** Open the slider behind a word. */
function find(n) {
  const t = n in PAINT ? tabs().find((x) => inTab(x).includes(n)) : where(n);
  if (t && t !== tab) open(t);
  const r = rows[n]; if (!r) return;
  r.row.scrollIntoView({ block: 'nearest' }); (r.input || r.row.querySelector('[aria-pressed="true"]') || r.row.querySelector('input,button')).focus({ preventScroll: true });
  if (r.input && table(n) === 'face' && !begin.broad.includes(n)) { glow(n); setTimeout(() => glow(null), 1100); }
}
function waitingFor() {
  $('words').setAttribute('aria-busy', !!thinking); $('say').textContent = thinking ? 'Stop' : 'Describe'; $('asked').readOnly = $('model').disabled = $('effort').disabled = !!thinking;
  $('asked').placeholder = talk ? 'older, kinder, in a hat' : 'a retired boxer who bakes';
}
/** Which Claude is asked and how hard it thinks: the usual, unless something else was picked here. */
const titled = (v) => (/^[a-z]+$/.test(v) ? v[0].toUpperCase() + v.slice(1) : v), EFFORT = { xhigh: 'very high' };
function choices(kind) {
  const usual = begin.asks[kind], all = begin.asks[kind + 's'], mine = remembered('creator-' + kind), box = $(kind);
  box.replaceChildren(...all.map((v) => make('option', { value: v, textContent: (kind === 'model' ? titled(v) : EFFORT[v] || v) + (v === usual ? ' (usual)' : '') })));
  box.value = all.includes(mine) ? mine : usual;
  box.onchange = () => { if (box.value === usual) forget('creator-' + kind); else remember('creator-' + kind, box.value); };
}
let hushing = null;
function hush() { if (!thinking) return; thinking = null; hushing = ask('hush').catch(() => {}); told(); }
async function say(words, who = null) {
  if (!words.trim()) { $('asked').focus(); return; }
  hush(); const mine = thinking = { words, model: $('model').value, effort: $('effort').value }, asked = structuredClone(recipe), before = asked, had = key, typed = named && recipe.name;
  const last = talk && { asked: talk.words, ...(talk.who === 'same' ? { before: Object.fromEntries(talk.chosen.map((n) => [n, talk.before.wears[n] ?? talk.before.colours[n] ?? talk.before.face[n] ?? talk.before.body[n] ?? talk.before.skin?.[n] ?? controls[n]?.rest ?? begin.wears[n] ?? begin.colours[n]])) } : {}) };
  tell(); told(); setTimeout(() => { if (thinking === mine) { mine.slow = true; told(); } }, 14000);
  try {
    await hushing; if (thinking !== mine) return;         // or the last one's stop would stop this
    const got = await ask('describe', { recipe: asked, words, who, last, model: mine.model, effort: mine.effort });
    while (pulling && thinking === mine) await new Promise((r) => setTimeout(r, 60));
    if (thinking !== mine) return;
    thinking = null;
    let next = got.recipe;
    if (got.who === 'same' && !got.softened) {                       // whatever was moved by hand in the meantime stays moved
      next = structuredClone(recipe);
      for (const n of got.chosen) { if (locked(n)) continue; const t = n in begin.shelf ? 'wears' : n in PAINT ? 'colours' : table(n); if (n in got.recipe[t]) next[t][n] = got.recipe[t][n]; else delete next[t][n]; }
      if (got.recipe.name !== asked.name) next.name = got.recipe.name;
    } else if (got.who === 'new' && typed) next.name = typed;
    $('asked').value = ''; grow();
    become(next, got.who === 'same' ? had : null, { words, who: got.who, said: got.said, missing: got.missing, chosen: got.chosen, softened: got.softened, before, key: had, by: titled(mine.model) + ', ' + (EFFORT[mine.effort] || mine.effort) });
    if (stage.eye.view !== 'figure') { stage.view('face'); facing(); }
  } catch (e) { if (thinking === mine) { thinking = null; told(e instanceof No ? e.message : ''); if (!(e instanceof No)) trouble(e); } }
}
const grow = () => { const a = $('asked'); a.style.height = 'auto'; a.style.height = a.scrollHeight + 'px'; };

// --- keeping and building ---------------------------------------------------------------------------------------------

async function save(build = false, over = key) {
  if (!recipe.name.trim()) { tell('Give them a name first.', [], 4); $('name').focus(); return; }
  try {
    const { stem } = await ask('save', { recipe, over });
    key = stem; past[at] = JSON.stringify({ recipe, key, talk }); remember('creator', past[at]);
    people().catch(trouble);
    if (build) { await ask('build', { recipe, over: stem }); watch(); }
  } catch (e) {
    if (e instanceof No && e.answer.stem) tell(e.message + ' Replace them with this one?', [['Replace', () => save(build, e.answer.stem)], ['Cancel', () => {}]]);
    else if (e instanceof No && e.answer.faults) tell(e.message, [['Ease it back', ease]]);
    else trouble(e);
  }
}

let watching = false;
async function watch() {
  if (watching) return; watching = true;
  const box = $('built'), step = make('p', { className: 'step' }), shots = make('div', { className: 'shots' }), facts = make('ul'), title = make('h2');
  box.replaceChildren(make('button', { className: 'close', textContent: 'Close', onclick: () => { box.hidden = true; } }), title, step, shots, facts); box.hidden = false; $('build').disabled = true;
  try {
    for (;;) {
      const now = await (await fetch('/building')).json();
      title.textContent = now.name; box.dataset.state = now.state; step.textContent = now.step + (now.seconds != null ? ' · ' + now.seconds + ' s' : '');
      if (now.state !== 'working') {
        for (let i = 0; i < now.pictures; i++) shots.append(make('img', { src: '/picture/' + i + '?' + Date.now(), alt: now.name + [' in Flint by day', ' in Flint at dusk', ' in Flint, full length'][i] }));
        facts.replaceChildren(...[...(now.file ? [now.file] : []), ...now.report].map((t) => make('li', { textContent: t }))); break;
      }
      await new Promise((r) => setTimeout(r, 900));
    }
    box.hidden = false;
  } catch { stopped(); } finally { watching = false; $('build').disabled = !begin.can_build; }
}

// --- the page ---------------------------------------------------------------------------------------------------------------

function size() { stage.left = nine ? $('family').offsetHeight + 28 : $('people').offsetHeight + $('looks').offsetHeight + 14; }
function dusk(on) { document.documentElement.dataset.light = stage.light = on ? 'dusk' : 'day'; $('dusk').setAttribute('aria-pressed', on); }

async function main() {
  begin = await ask('start');
  for (const c of [...begin.controls, ...begin.body, ...begin.skin]) controls[c.name] = c;
  stage = new Stage($('view')); window.stage = stage;
  recipe = begin.first;
  try { const draft = JSON.parse(remembered('creator')); if (draft?.recipe) { ({ recipe } = await ask('check', { recipe: draft.recipe })); key = draft.key ?? null; talk = draft.talk ?? null; } } catch { /* nobody was left unfinished */ }
  $('broad').append(...begin.broad.map(slider));
  for (const t of tabs()) { const b = make('button', { id: 'tab-' + t, textContent: t[0].toUpperCase() + t.slice(1), onclick: () => open(t) }); b.setAttribute('role', 'tab'); b.setAttribute('aria-controls', 'fine'); b.dataset.tab = t; $('tabs').append(b); }
  $('tabs').onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const all = tabs(), t = all[(all.indexOf(tab) + d + all.length) % all.length]; open(t); $('tab-' + t).focus(); } };
  open('nose', false); fill(); hands($('view')); keep();
  dusk((remembered('creator-light') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dusk' : 'day')) === 'dusk');
  $('hint').hidden = !!remembered('creator-hint');
  for (const b of document.querySelectorAll('[data-view]')) b.onclick = () => { const v = b.dataset.view; stage.view(v === 'figure' ? v : 'face'); stage.turnTo(v === 'profile' ? Math.PI / 2 : v === 'figure' ? 0.42 : 0.28); facing(); };
  $('bare').onclick = () => { bare = !bare; $('bare').setAttribute('aria-pressed', bare); shape(); };
  $('clay').onclick = () => { stage.clay = !stage.clay; $('clay').setAttribute('aria-pressed', stage.clay); };
  $('dusk').onclick = () => { dusk(stage.light !== 'dusk'); remember('creator-light', stage.light); };
  $('feelings').append(...['', ...begin.feelings].map((f) => { const b = make('button', { textContent: f ? f[0].toUpperCase() + f.slice(1) : 'At rest', onclick: () => feels(f) }); b.dataset.feeling = f; b.setAttribute('aria-pressed', !f); return b; }));
  $('stranger').onclick = async () => { try { become((await ask('somebody', { recipe, seed: seed() })).recipe); } catch (e) { trouble(e); } };
  $('more').onclick = $('again').onclick = $('wild').onchange = family; $('stay').onclick = leave;
  $('undo').onclick = () => go(-1); $('redo').onclick = () => go(1); $('save').onclick = () => save(); $('build').onclick = () => save(true);
  $('build').disabled = !begin.can_build; if (!begin.can_build) $('build').title = 'Blender isn’t installed where the creator looks for it';
  choices('model'); choices('effort'); $('words').hidden = !begin.can_describe; told();
  $('words').onsubmit = (e) => { e.preventDefault(); if (thinking) hush(); else say($('asked').value); };
  $('asked').oninput = grow;
  $('asked').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!thinking) $('words').requestSubmit(); } };
  $('name').oninput = () => { recipe.name = $('name').value; named = !!recipe.name.trim(); };
  $('name').onchange = () => { recipe.name = $('name').value = $('name').value.trim().replace(/\s+/g, ' '); keep(); };
  $('name').onkeydown = (e) => { if (e.key === 'Enter') $('name').blur(); };
  addEventListener('keydown', (e) => {
    const c = e.ctrlKey || e.metaKey, k = e.key.toLowerCase(), typing = e.target === $('name') || e.target === $('asked');
    if (c && k === 's') { e.preventDefault(); $('name').blur(); save(); }
    else if (c && !typing && (k === 'z' || k === 'y')) { e.preventDefault(); if (nine) leave(); else go(k === 'y' || e.shiftKey ? 1 : -1); }
    else if (e.key === 'Escape') { if (nine) leave(); else if (thinking) hush(); else $('built').hidden = true; }
  });
  addEventListener('resize', size); size();
  const frame = (now) => { while (queue.length && queue[0]()) queue.shift(); stage.render(now); requestAnimationFrame(frame); };
  await shape(); requestAnimationFrame(frame); document.body.classList.add('ready');
  await people(); size();
  if ((await (await fetch('/building')).json()).state === 'working') watch();
}
main().catch((e) => { console.error(e); tell(e.message); });
