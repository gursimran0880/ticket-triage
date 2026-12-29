/* Draws the flowcharts. flow(id, nodes, links): a node is [x, y, width, height, kind, html],
   a link is [from, to, options]. The page also checks itself, see problems() at the end. */
const stroke = (d) => `<svg width="30" height="30" viewBox="0 0 30 30" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${d}</svg>`;
const icon = {
  mail: stroke('<rect x="3" y="7" width="24" height="17" rx="2.5"/><path d="M4 9l11 8 11-8"/>'),
  person: stroke('<circle cx="15" cy="10" r="5"/><path d="M5 26c1-6 5-8.500 10-8.500s9 2.500 10 8.500"/>'),
  laptop: stroke('<rect x="6" y="6" width="18" height="13" rx="2"/><path d="M2.500 24h25"/>'),
  book: stroke('<path d="M15 8c-3-2.500-7-3-11-2.500v18c4-.5 8 0 11 2.500 3-2.500 7-3 11-2.500v-18c-4-.5-8 0-11 2.500zM15 8v18"/>'),
  lock: stroke('<rect x="6" y="13" width="18" height="13" rx="2.500"/><path d="M10 13V9a5 5 0 0110 0v4"/>'),
  cloud: stroke('<path d="M8.500 23h13a5 5 0 001-9.900A7.500 7.500 0 008.300 12 5.600 5.600 0 008.500 23z"/>'),
  box: stroke('<path d="M4 9.500L15 4l11 5.500v11L15 26 4 20.500zM4 9.500L15 15l11-5.500M15 15v11"/>'),
  code: stroke('<path d="M10 9l-6 6 6 6M20 9l6 6-6 6M17 6l-4 18"/>'),
  check: stroke('<circle cx="15" cy="15" r="11"/><path d="M10 15.500l3.500 3.500 7-7.500"/>'),
  eye: stroke('<path d="M2.500 15S7 7 15 7s12.500 8 12.500 8S23 23 15 23 2.500 15 2.500 15z"/><circle cx="15" cy="15" r="3.500"/>'),
  think: stroke('<circle cx="15" cy="15" r="4"/><path d="M15 4v4M15 22v4M4 15h4M22 15h4M7.200 7.200l2.900 2.900M19.900 19.900l2.900 2.900M22.800 7.200l-2.900 2.900M10.100 19.900l-2.900 2.900"/>'),
};

function flow(id, nodes, links = []) {
  const root = document.getElementById(id);
  const at = {};
  let html = '', shapes = '', tags = '';
  for (const [name, [x, y, w, h, kind, inner]] of Object.entries(nodes)) {
    at[name] = { x, y, w, h };
    if (kind.includes('diamond')) shapes += `<polygon points="${x + w / 2},${y} ${x + w},${y + h / 2} ${x + w / 2},${y + h} ${x},${y + h / 2}" fill="#fff" stroke="#0b0b0b" stroke-width="1.8" stroke-linejoin="round"/>`;
    html += `<div class="n ${kind}" data-name="${name}" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px${kind.includes('zone') ? ';z-index:0' : ';z-index:2'}">${inner}</div>`;
  }
  const side = ({ x, y, w, h }, s, shift = 0) =>
    s === 't' ? [x + w / 2 + shift, y] : s === 'b' ? [x + w / 2 + shift, y + h] : s === 'l' ? [x, y + h / 2 + shift] : [x + w, y + h / 2 + shift];
  const white = root.closest('.cover');
  let lines = '';
  for (const [from, to, o = {}] of links) {
    const a = at[from], b = at[to];
    const s = o.from ?? (b.y >= a.y + a.h ? 'b' : b.x >= a.x + a.w ? 'r' : b.x + b.w <= a.x ? 'l' : 't');
    const e = o.to ?? { b: 't', r: 'l', l: 'r', t: 'b' }[s];
    const p = side(a, s, o.shiftFrom), q = side(b, e, o.shiftTo);
    const upright = (k) => k === 't' || k === 'b';
    let points;
    if (o.via) points = [p, ...o.via, q];
    else if (upright(s) && upright(e)) { const m = o.mid ?? (p[1] + q[1]) / 2; points = [p, [p[0], m], [q[0], m], q]; }
    else if (!upright(s) && !upright(e)) { const m = o.mid ?? (p[0] + q[0]) / 2; points = [p, [m, p[1]], [m, q[1]], q]; }
    else points = [p, upright(s) ? [p[0], q[1]] : [q[0], p[1]], q];
    points = points.filter((v, i) => !i || Math.hypot(v[0] - points[i - 1][0], v[1] - points[i - 1][1]) > 0.5);
    const color = white ? '#fff' : o.pale ? '#9a9a9a' : '#0b0b0b';
    const [ux, uy] = (() => { const u = points.at(-2), v = points.at(-1), d = Math.hypot(v[0] - u[0], v[1] - u[1]); return [(v[0] - u[0]) / d, (v[1] - u[1]) / d]; })();
    const tip = points.at(-1).slice();
    const last = o.plain ? tip : [tip[0] - ux * 7, tip[1] - uy * 7];
    let d = `M${points[0]}`;
    points.slice(1, -1).forEach((v, i) => { // rounded corners
      const u = points[i], w = points[i + 2];
      const near = (t) => { const L = Math.hypot(t[0] - v[0], t[1] - v[1]), r = Math.min(9, L / 2); return [v[0] + (t[0] - v[0]) * r / L, v[1] + (t[1] - v[1]) * r / L]; };
      d += `L${near(u)}Q${v} ${near(w)}`;
    });
    d += `L${last}`;
    lines += `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.8" ${o.dash ? 'stroke-dasharray="5 5"' : ''}/>`;
    if (!o.plain) lines += `<polygon points="${tip} ${tip[0] - ux * 10 - uy * 5},${tip[1] - uy * 10 + ux * 5} ${tip[0] - ux * 10 + uy * 5},${tip[1] - uy * 10 - ux * 5}" fill="${color}"/>`;
    if (o.label) {
      let best = [0, 0, 0];
      points.slice(1).forEach((v, i) => { const u = points[i], L = Math.hypot(v[0] - u[0], v[1] - u[1]); if (L > best[2]) best = [(u[0] + v[0]) / 2, (u[1] + v[1]) / 2, L]; });
      const [lx, ly] = o.at ?? best;
      tags += `<span class="tag ${o.wash ? 'onwash' : ''}" style="left:${lx}px;top:${ly}px;z-index:3">${o.label}</span>`;
    }
  }
  root.innerHTML += `<svg class="lines" style="z-index:1">${lines}${shapes}</svg>${html}${tags}`;
}

/** Page numbers, contents, then a self-check: text that doesn't fit and boxes that collide. */
function finish() {
  const pages = [...document.querySelectorAll('.page')];
  pages.forEach((page, i) => {
    if (i) page.insertAdjacentHTML('beforeend', `<footer><span>How Ticket Triage works</span><span>${i + 1}</span></footer>`);
    if (page.id) for (const spot of document.querySelectorAll(`[data-page="${page.id}"]`)) spot.innerHTML = `<a class="go" href="#${page.id}">${i + 1}</a>`;
  });
  const bad = [];
  pages.forEach((page, i) => {
    const say = (what) => bad.push(`page ${i + 1}: ${what}`);
    const limit = page.getBoundingClientRect().bottom - 52;
    for (const el of page.children) if (!el.matches('footer, .scrawl') && el.getBoundingClientRect().bottom > limit + 1) say(`runs off the page: ${el.textContent.trim().slice(0, 40)}`);
    for (const el of page.querySelectorAll('.n')) if (el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1) say(`text too big for box "${el.dataset.name}" (${el.scrollWidth}x${el.scrollHeight} in ${el.clientWidth}x${el.clientHeight})`);
    for (const f of page.querySelectorAll('.flow')) {
      const box = f.getBoundingClientRect();
      const items = [...f.querySelectorAll('.n:not(.zone), .tag')];
      items.forEach((a, k) => {
        const r = a.getBoundingClientRect();
        if (r.left < box.left - 1 || r.right > box.right + 1 || r.bottom > box.bottom + 1 || r.top < box.top - 1) say(`"${a.dataset.name ?? a.textContent}" leaves its picture`);
        for (const b of items.slice(k + 1)) {
          const s = b.getBoundingClientRect();
          if (r.left < s.right - 1 && s.left < r.right - 1 && r.top < s.bottom - 1 && s.top < r.bottom - 1) say(`"${a.dataset.name ?? a.textContent}" overlaps "${b.dataset.name ?? b.textContent}"`);
        }
      });
    }
  });
  document.documentElement.dataset.problems = JSON.stringify(bad);
}

/** Text sizes are only right once the fonts have arrived. */
async function start() {
  await Promise.all(['16px Sans', '16px Mono', '16px Hand', '600 16px Newsreader'].map((font) => document.fonts.load(font)));
  finish();
}
