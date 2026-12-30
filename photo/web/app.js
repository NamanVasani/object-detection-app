'use strict';
const $ = selector => document.querySelector(selector);
const SIDE = 1920, SEND_LIMIT = 3.8 * 1024 * 1024;
const state = {photo: null, blob: null, found: [], size: [1, 1], only: null, run: 0};

const SAMPLES = [['road', 'Road in Bengaluru'], ['bus-stop', 'Bus stop near Howrah'], ['cart', 'Bullock cart'], ['table', 'Dining table']];

function say(text) { $('#message').textContent = text; $('#message').hidden = !text; }
function place() { return $('input[name="place"]:checked').value; }
function things() { return [...document.querySelectorAll('#thing-list input:checked')].map(box => box.value); }

/* Turn any photo the browser can open (HEIC on iPhone included) into a JPEG that is small enough to send. */
async function prepare(file) {
  const picture = new Image();
  const url = URL.createObjectURL(file);
  try {
    picture.src = url;
    await picture.decode();
    const scale = Math.min(1, SIDE / Math.max(picture.naturalWidth, picture.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(picture.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(picture.naturalHeight * scale));
    const pen = canvas.getContext('2d');
    pen.fillStyle = '#fff';
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(picture, 0, 0, canvas.width, canvas.height);
    for (const quality of [0.92, 0.82, 0.7]) {
      const blob = await new Promise(done => canvas.toBlob(done, 'image/jpeg', quality));
      if (blob && blob.size <= SEND_LIMIT) return {canvas, blob};
    }
    throw new Error('large');
  } finally { URL.revokeObjectURL(url); }
}

async function open(file) {
  if (!file) return;
  say('');
  let ready;
  try { ready = await prepare(file); } catch { say('This file could not be opened as a photo. Try a JPG or PNG.'); return; }
  state.photo = ready.canvas;
  state.blob = ready.blob;
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = URL.createObjectURL(ready.blob);
  $('#photo').src = state.url;
  $('#empty').hidden = true;
  $('#view').hidden = false;
  await $('#photo').decode().catch(() => {});
  check();
  $('#view').scrollIntoView({block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
}

async function check() {
  if (!state.blob) return;
  const run = ++state.run;
  state.found = [];
  state.only = null;
  show();
  $('#results').hidden = true;
  if (place() === 'cctv' && !things().length) { $('#busy').hidden = true; $('#results').hidden = true; say('Choose at least one thing to find.'); return; }
  say('');
  $('#busy').hidden = false;
  let data, problem = '';
  try {
    const query = new URLSearchParams({place: place(), find: things().join(',')});
    const reply = await fetch('/api/check?' + query, {method: 'POST', body: state.blob, headers: {'Content-Type': 'image/jpeg'}, signal: AbortSignal.timeout(90000)});
    data = await reply.json().catch(() => ({}));
    if (!reply.ok) problem = data.error || 'The check did not finish. Try again in a minute.';
  } catch { problem = 'The check did not finish. Check your internet, then try again.'; }
  if (run !== state.run) return;  // a newer photo or place was chosen meanwhile
  $('#busy').hidden = true;
  if (problem) { say(problem); return; }
  state.found = data.found;
  state.size = [data.width, data.height];
  wipe(100);
  show();
}

function colour(item) { return item.name === 'No helmet' ? '#c8102e' : '#ffc915'; }
function shown() { return state.found.filter(item => !state.only || item.name === state.only); }

/* Boxes first, then names on top; a name steps aside when another name is already there. */
function mark(canvas, width, height, density) {
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  const pen = canvas.getContext('2d');
  pen.scale(density, density);
  const sx = width / state.size[0], sy = height / state.size[1], placed = [];
  const line = Math.max(2, width / 420), text = Math.max(12, Math.min(26, width / 58)), tall = text * 1.45;
  const list = shown();
  for (const item of list) {
    const [x1, y1, x2, y2] = item.box;
    pen.lineWidth = line + 2; pen.strokeStyle = 'rgba(20,24,29,.75)'; pen.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    pen.lineWidth = line; pen.strokeStyle = colour(item); pen.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
  }
  pen.font = `800 ${text}px Overpass, Arial, sans-serif`;
  pen.textBaseline = 'middle';
  for (const item of list) {
    const wide = pen.measureText(item.name).width + text;
    const left = Math.max(0, Math.min(item.box[0] * sx, width - wide));
    const start = Math.max(0, item.box[1] * sy - tall);
    const free = top => top >= 0 && top + tall <= height && placed.every(p => top + tall <= p.top || p.top + tall <= top || left + wide <= p.left || p.left + p.wide <= left);
    const top = [0, 1, -1, 2, -2, 3].map(step => start + step * tall).find(free);
    if (top === undefined) continue;  // no room: the box stays, and the cut-out below still has the name
    placed.push({top, left, wide});
    pen.fillStyle = '#14181d'; pen.fillRect(left, top, wide, tall);
    pen.fillStyle = colour(item); pen.fillRect(left + 1.5, top + 1.5, wide - 3, tall - 3);
    pen.fillStyle = item.name === 'No helmet' ? '#fff' : '#14181d';
    pen.fillText(item.name, left + text / 2, top + tall / 2 + text * 0.08);
  }
}

function wipe(value) {
  value = Number(value);
  $('#wipe').value = value;
  $('#marked').style.clipPath = `inset(0 ${100 - value}% 0 0)`;
  $('#divider').style.left = value + '%';
  $('#divider').hidden = value === 0 || value === 100;
  document.querySelectorAll('[data-wipe]').forEach(button => {
    const own = Number(button.dataset.wipe);
    button.setAttribute('aria-pressed', String(own === value || (own === 50 && value > 0 && value < 100)));
  });
}

/* The object with a little space around it, never stretched. */
function cutout(item, side) {
  const [x1, y1, x2, y2] = item.box, scale = state.photo.width / state.size[0];
  const pad = 0.08 * Math.max(x2 - x1, y2 - y1);
  const left = Math.max(0, (x1 - pad) * scale), top = Math.max(0, (y1 - pad) * scale);
  const wide = Math.min(state.photo.width, (x2 + pad) * scale) - left, tall = Math.min(state.photo.height, (y2 + pad) * scale) - top;
  const canvas = document.createElement('canvas');
  const pen = canvas.getContext('2d');
  if (side) {  // square tile for the page
    canvas.width = canvas.height = side;
    const fit = Math.min(side / wide, side / tall);
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(state.photo, left, top, wide, tall, (side - wide * fit) / 2, (side - tall * fit) / 2, wide * fit, tall * fit);
  } else {  // full quality for saving
    canvas.width = Math.round(wide); canvas.height = Math.round(tall);
    pen.drawImage(state.photo, left, top, wide, tall, 0, 0, canvas.width, canvas.height);
  }
  return canvas;
}

function numbered() {
  const seen = {};
  return state.found.map(item => ({...item, number: (seen[item.name] = (seen[item.name] || 0) + 1)}));
}

function show() {
  if (!state.photo) return;
  const photo = $('#photo');
  mark($('#boxes'), photo.clientWidth || state.size[0], photo.clientHeight || state.size[1], window.devicePixelRatio || 1);
  const found = numbered(), totals = {};
  found.forEach(item => { totals[item.name] = (totals[item.name] || 0) + 1; });
  $('#results').hidden = !$('#busy').hidden;
  $('#total').textContent = found.length ? `${found.length} ${found.length === 1 ? 'thing' : 'things'} found` : 'Nothing found in this photo';
  $('#save-all').hidden = !found.length;
  const names = Object.entries(totals).map(([name, count]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.append(name + ' ', Object.assign(document.createElement('b'), {textContent: count}));
    button.setAttribute('aria-pressed', String(state.only === name));
    button.onclick = () => { state.only = state.only === name ? null : name; show(); };
    return button;
  });
  if (names.length > 1) {
    const all = Object.assign(document.createElement('button'), {type: 'button', textContent: 'All'});
    all.setAttribute('aria-pressed', String(!state.only));
    all.onclick = () => { state.only = null; show(); };
    names.unshift(all);
  }
  $('#names').replaceChildren(...names);
  $('#cuts').replaceChildren(...found.filter(item => !state.only || item.name === state.only).map(item => {
    const card = Object.assign(document.createElement('button'), {type: 'button', className: 'cut'});
    const label = totals[item.name] > 1 ? `${item.name} ${item.number}` : item.name;
    const plate = Object.assign(document.createElement('span'), {className: 'plate' + (item.name === 'No helmet' ? ' alert' : ''), textContent: label});
    card.append(cutout(item, 400), plate, Object.assign(document.createElement('small'), {textContent: `${Math.round(item.score * 100)}% sure`}));
    card.setAttribute('aria-label', `Open ${label}`);
    card.onclick = () => { $('#big-img').src = cutout(item).toDataURL('image/jpeg', 0.92); $('#big-img').alt = label; $('#big-name').textContent = label; $('#big').showModal(); };
    return card;
  }));
}

function save(blob, name) {
  const link = Object.assign(document.createElement('a'), {href: URL.createObjectURL(blob), download: name});
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

/* A plain (uncompressed) ZIP: JPEGs do not shrink further, so no library is needed. */
const CRC = Uint32Array.from({length: 256}, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
function crc32(bytes) { let c = ~0; for (const b of bytes) c = CRC[(c ^ b) & 255] ^ (c >>> 8); return ~c >>> 0; }
function zip(files) {
  const parts = [], list = [];
  let at = 0;
  const head = (sign, file, extra) => {
    const view = new DataView(new ArrayBuffer(sign === 0x04034b50 ? 30 : 46));
    let o = 0;
    const u16 = v => { view.setUint16(o, v, true); o += 2; }, u32 = v => { view.setUint32(o, v, true); o += 4; };
    u32(sign); if (extra !== undefined) u16(20);
    u16(20); u16(0x0800); u16(0); u16(0); u16(0x5c21); u32(file.crc); u32(file.data.length); u32(file.data.length); u16(file.name.length); u16(0);
    if (extra !== undefined) { u16(0); u16(0); u16(0); u32(0); u32(extra); }
    return new Uint8Array(view.buffer);
  };
  for (const [name, data] of files) {
    const file = {name: new TextEncoder().encode(name), data, crc: crc32(data)};
    const local = head(0x04034b50, file);
    list.push(head(0x02014b50, file, at), file.name);
    parts.push(local, file.name, data);
    at += local.length + file.name.length + data.length;
  }
  const size = list.reduce((sum, part) => sum + part.length, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true); end.setUint32(12, size, true); end.setUint32(16, at, true);
  return new Blob([...parts, ...list, end.buffer], {type: 'application/zip'});
}

async function jpeg(canvas) {
  const blob = await new Promise(done => canvas.toBlob(done, 'image/jpeg', 0.92));
  return blob;
}

$('#save-all').onclick = async () => {
  const files = [];
  for (const item of numbered()) files.push([`${item.name.replace(/ /g, '-')}-${item.number}.jpg`, new Uint8Array(await (await jpeg(cutout(item))).arrayBuffer())]);
  save(zip(files), 'cut-outs.zip');
};
$('#save-photo').onclick = async () => {
  const canvas = document.createElement('canvas'), marks = document.createElement('canvas');
  canvas.width = state.photo.width; canvas.height = state.photo.height;
  mark(marks, canvas.width, canvas.height, 1);
  const pen = canvas.getContext('2d');
  pen.drawImage(state.photo, 0, 0);
  pen.drawImage(marks, 0, 0);
  save(await jpeg(canvas), 'marked-photo.jpg');
};
$('#again').onclick = () => {
  state.run++; state.photo = state.blob = null; state.found = [];
  $('#view').hidden = true; $('#results').hidden = true; $('#empty').hidden = false; say('');
  $('#file').value = ''; $('#shot').value = ''; $('#file').focus();
};
for (const id of ['#file', '#shot']) $(id).onchange = event => open(event.target.files[0]);
$('#wipe').oninput = event => wipe(event.target.value);
document.querySelectorAll('[data-wipe]').forEach(button => { button.onclick = () => wipe(button.dataset.wipe); });
document.querySelectorAll('input[name="place"]').forEach(input => { input.onchange = () => { $('#things').hidden = place() !== 'cctv'; check(); }; });
$('#big-close').onclick = () => $('#big').close();
$('#big').onclick = event => { if (event.target === $('#big')) $('#big').close(); };
document.addEventListener('dragover', event => { event.preventDefault(); $('#empty').classList.add('over'); });
document.addEventListener('dragleave', event => { if (!event.relatedTarget) $('#empty').classList.remove('over'); });
document.addEventListener('drop', event => { event.preventDefault(); $('#empty').classList.remove('over'); open(event.dataTransfer.files[0]); });
document.addEventListener('paste', event => open([...event.clipboardData.files].find(file => file.type.startsWith('image/'))));
let resizing;
addEventListener('resize', () => { clearTimeout(resizing); resizing = setTimeout(show, 120); });

$('#samples').append(...SAMPLES.map(([file, title]) => {
  const button = Object.assign(document.createElement('button'), {type: 'button'});
  button.append(Object.assign(new Image(), {src: `samples/${file}.jpg`, alt: '', loading: 'lazy'}), title);
  button.onclick = async () => {
    try { open(await (await fetch(`samples/${file}.jpg`)).blob()); } catch { say('The sample photo could not be loaded. Try again.'); }
  };
  return button;
}));
fetch('/api/options').then(reply => reply.json()).then(({groups, chosen}) => {
  $('#thing-list').append(...groups.map(group => {
    const label = document.createElement('label');
    const box = Object.assign(document.createElement('input'), {type: 'checkbox', value: group, checked: chosen.includes(group)});
    box.onchange = check;
    label.append(box, group);
    return label;
  }));
}).catch(() => {});
document.fonts?.ready.then(show);
wipe(100);
