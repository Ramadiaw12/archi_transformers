const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const API = 'http://localhost:8000';                       // adresse de votre FastAPI
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches, rnd = Math.random;
const C = {wh: '#E9E1CF', c: '#B7D3A8', d: '#6E9A67', m: '#A39B86', ln: '#26302A', bk: '#0F1411'};
const esc = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));

/* ---------- API avec repli en mode démo ---------- */
function live(v) { $$('.st').forEach(e => { e.textContent = v ? 'API connectée' : 'mode démo'; e.classList.toggle('live', v); }); }
async function call(path, body, mock) {
  try {
    const r = await fetch(API + path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!r.ok) throw 0;
    live(true); return await r.json();
  } catch { live(false); return mock(); }
}

/* ---------- Données des modèles (valeurs de démo à remplacer) ---------- */
const sentence = ['Le', 'chat', 'dort', 'sur', 'le', 'canapé', 'du', 'salon'];
const M = {
  energy: {n: 'EnergyTransformer', t: 'Prévision de séries temporelles', p: '1,2 M', k: 'MAE', v: '2,1', s: 'Encodeur',
    layers: ['Projection des mesures', 'Encodage positionnel', 'Auto-attention multi-têtes', 'Feed-forward', 'Tête de régression'],
    tok: ['t-7', 't-6', 't-5', 't-4', 't-3', 't-2', 't-1', 't'], causal: false, note: 'Encodeur : chaque pas de temps regarde le passé et le futur de la fenêtre.'},
  gpt: {n: 'MiniGPT', t: 'Génération de texte', p: '3,4 M', k: 'Perplexité', v: '18,7', s: 'Décodeur',
    layers: ['Embedding des tokens', 'Embedding de position', 'Attention masquée', 'Feed-forward', 'Tête de langage'],
    tok: sentence, causal: true, note: 'Décodeur : le masque causal interdit de regarder les mots suivants.'},
  bert: {n: 'MiniBERT', t: 'Mots masqués', p: '2,8 M', k: 'Top-3', v: '71 %', s: 'Encodeur',
    layers: ['Embedding des tokens', 'Position et segment', 'Attention bidirectionnelle', 'Feed-forward', 'Tête MLM'],
    tok: sentence, causal: false, note: 'Encodeur bidirectionnel : chaque mot regarde sa gauche et sa droite.'}
};

/* ---------- Routeur (une page par hash) ---------- */
const pages = ['overview', 'energy', 'gpt', 'bert', 'arch'];
const init = {overview: () => mlp(), energy: () => E ? ch.draw() : runEnergy(), arch: () => arch()};
function route() {
  const k = (location.hash.match(/#\/(\w+)/) || [])[1], id = pages.includes(k) ? k : 'overview';
  pages.forEach(p => $('#' + p).hidden = p !== id);
  $$('#nav a').forEach(a => a.classList.toggle('on', a.hash === '#/' + id));
  scrollTo(0, 0); (init[id] || (() => {}))();
}
addEventListener('hashchange', route);
addEventListener('resize', () => { const k = (location.hash.match(/#\/(\w+)/) || [])[1]; (init[k] || init.overview)(); });

/* ---------- Vue d’ensemble : MLP animé + cartes ---------- */
$('#cards').innerHTML = Object.entries(M).map(([k, m]) => `<a class="card" href="#/${k}"><small>${m.t}</small><h3>${m.n}</h3>
  <dl><div><dt>Paramètres</dt><dd>${m.p}</dd></div><div><dt>${m.k}</dt><dd>${m.v}</dd></div></dl><span class="tag">${m.s}</span></a>`).join('');
let mlpOn = false;
function mlp() {
  if (mlpOn) return; mlpOn = true;
  const c = $('#mlp'), g = c.getContext('2d'), S = [4, 6, 6, 5, 3], L = S.length; let t = 0;
  (function f() {
    if ($('#overview').hidden) { mlpOn = false; return; }
    const d = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    if (c.width !== Math.round(W * d)) { c.width = W * d; c.height = H * d; }
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H);
    t += .012; const k = t * 1.1, ph = k % (L + 1), cy = Math.floor(k / (L + 1));
    const h = (a, b) => { const v = Math.sin(a * 127.1 + b * 311.7 + cy * 74.7) * 43758.5; return v - Math.floor(v); };
    const gap = Math.min(H / 7.5, 38), P = S.map((n, l) => Array.from({length: n}, (_, i) => ({x: W * (.1 + .8 * l / (L - 1)), y: H / 2 - 8 + (i - (n - 1) / 2) * gap})));
    const act = (l, i) => Math.max(0, 1 - Math.abs(ph - l)) * (.4 + .6 * h(l, i));
    for (let l = 0; l < L - 1; l++) P[l].forEach((a, i) => P[l + 1].forEach((b, j) => {
      g.strokeStyle = 'rgba(233,225,207,.07)'; g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
      const on = act(l, i);
      if (on > .12 && ph <= l + 1.1 && h(l * 10 + i, j) > .3) {
        g.strokeStyle = `rgba(183,211,168,${on * .5})`; g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
        const p = Math.min(1, ph - l); g.fillStyle = `rgba(233,225,207,${on})`;
        g.beginPath(); g.arc(a.x + (b.x - a.x) * p, a.y + (b.y - a.y) * p, 2.2, 0, 7); g.fill();
      }
    }));
    P.forEach((ly, l) => {
      ly.forEach((n, i) => {
        const a = act(l, i); g.shadowColor = C.c; g.shadowBlur = 18 * a;
        g.fillStyle = `rgba(183,211,168,${.1 + a * .9})`; g.strokeStyle = `rgba(233,225,207,${.3 + a * .5})`;
        g.beginPath(); g.arc(n.x, n.y, 5.5 + a * 2.5, 0, 7); g.fill(); g.stroke();
      });
      g.shadowBlur = 0; g.fillStyle = 'rgba(163,155,134,.9)'; g.font = '11px Figtree,sans-serif'; g.textAlign = 'center';
      g.fillText(['Entrée', 'Cachée 1', 'Cachée 2', 'Cachée 3', 'Sortie'][l], ly[0].x, H - 10);
    });
    if (!reduce) requestAnimationFrame(f);
  })();
}

/* ---------- Graphique interactif (canvas, survol + infobulle) ---------- */
function Chart(c) {
  const g = c.getContext('2d'), p = {l: 36, r: 10, t: 14, b: 20}; let D, hv = -1;
  function draw() {
    if (!D || !c.clientWidth) return;
    const d = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    c.width = W * d; c.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
    const vs = D.series.filter(s => s.on), all = vs.flatMap(s => s.data.filter(v => v != null));
    const lo = Math.min(...all) - 2, hi = Math.max(...all) + 2;
    const X = i => p.l + i / (D.n - 1) * (W - p.l - p.r), Y = v => H - p.b - (v - lo) / (hi - lo) * (H - p.t - p.b);
    g.font = '11px Figtree,sans-serif'; g.textAlign = 'right';
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, y = Y(v);
      g.strokeStyle = C.ln; g.beginPath(); g.moveTo(p.l, y); g.lineTo(W - p.r, y); g.stroke();
      g.fillStyle = C.m; g.fillText(Math.round(v), p.l - 6, y + 3);
    }
    const x0 = X(D.split - 1);
    g.fillStyle = 'rgba(183,211,168,.06)'; g.fillRect(x0, p.t, W - p.r - x0, H - p.t - p.b);
    g.fillStyle = C.m; g.textAlign = 'left'; g.fillText('Prévision', x0 + 6, p.t + 11);
    vs.forEach(s => {
      g.strokeStyle = s.color; g.lineWidth = s.w || 1.8; g.setLineDash(s.dash ? [5, 4] : []); g.beginPath();
      let st = false; s.data.forEach((v, i) => { if (v == null) return; st ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)); st = true; });
      g.stroke();
    });
    g.setLineDash([]);
    if (hv >= 0) {
      const x = X(hv); g.strokeStyle = C.m; g.beginPath(); g.moveTo(x, p.t); g.lineTo(x, H - p.b); g.stroke();
      const rows = vs.filter(s => s.data[hv] != null);
      rows.forEach(s => { g.fillStyle = s.color; g.beginPath(); g.arc(x, Y(s.data[hv]), 3.5, 0, 7); g.fill(); });
      const lines = [`Heure ${hv}`].concat(rows.map(s => `${s.name} : ${s.data[hv].toFixed(1)}`));
      const w = Math.max(...lines.map(l => g.measureText(l).width)) + 16, bx = x + w + 14 > W ? x - w - 10 : x + 10;
      g.fillStyle = 'rgba(15,20,17,.94)'; g.strokeStyle = C.ln; g.beginPath(); g.roundRect(bx, p.t + 16, w, lines.length * 16 + 8, 8); g.fill(); g.stroke();
      lines.forEach((l, i) => { g.fillStyle = i ? rows[i - 1].color : C.m; g.fillText(l, bx + 8, p.t + 32 + i * 16); });
    }
  }
  c.onpointermove = e => {
    const r = c.getBoundingClientRect();
    hv = Math.max(0, Math.min(D.n - 1, Math.round((e.clientX - r.left - p.l) / (r.width - p.l - p.r) * (D.n - 1)))); draw();
  };
  c.onpointerleave = () => { hv = -1; draw(); };
  return {set: d => { D = d; draw(); }, draw};
}
const ch = Chart($('#e-chart'));

/* ---------- EnergyTransformer ---------- */
let E = null;
$('#e-n').oninput = e => $('#e-nv').textContent = e.target.value;
$('#e-run').onclick = () => runEnergy();
function runEnergy() {
  const h = +$('#e-h').value, N = +$('#e-n').value, S = 96, n = S + h;
  const f = t => 50 + 20 * Math.sin(2 * Math.PI * t / 24) + 8 * Math.sin(2 * Math.PI * t / 168);
  const y = Array.from({length: n}, (_, t) => f(t) + (rnd() - .5) * N);
  return call('/predict/energy', {series: y.slice(0, S), horizon: h}, () => ({forecast: y.slice(S).map(v => v + (rnd() - .5) * 3)})).then(r => {
    const pad = a => Array(S - 1).fill(null).concat([y[S - 1]], a);
    const nv = y.slice(0, S); for (let t = S; t < n; t++) nv[t] = nv[t - 24];
    const ma = y.slice(S - 24, S).reduce((a, b) => a + b) / 24;
    E = {n, split: S, series: [
      {name: 'Réel', data: y, color: C.wh, on: true},
      {name: 'EnergyTransformer', data: pad(r.forecast), color: C.c, w: 2.6, on: true},
      {name: 'Saisonnière naïve', data: pad(nv.slice(S)), color: C.d, dash: true, on: true},
      {name: 'Moyenne mobile', data: pad(Array(h).fill(ma)), color: C.m, dash: true, on: false}]};
    $('#e-chips').innerHTML = E.series.map((s, i) => `<button data-i="${i}" class="${s.on ? 'on' : ''}" style="${s.on ? '' : ''}">${s.name}</button>`).join('');
    const rows = E.series.slice(1).map(s => {
      const e = s.data.slice(S).map((v, i) => v - y[S + i]);
      return {n: s.name, mae: e.reduce((a, b) => a + Math.abs(b), 0) / h, rmse: Math.sqrt(e.reduce((a, b) => a + b * b, 0) / h)};
    }), best = Math.min(...rows.map(r => r.mae));
    $('#e-tab').innerHTML = '<tr><th>Modèle</th><th>MAE</th><th>RMSE</th></tr>' +
      rows.map(r => `<tr class="${r.mae === best ? 'best' : ''}"><td>${r.n}</td><td>${r.mae.toFixed(2)}</td><td>${r.rmse.toFixed(2)}</td></tr>`).join('');
    ch.set(E);
  });
}
$('#e-chips').onclick = e => { const i = e.target.dataset.i; if (i == null || !E) return; E.series[i].on = !E.series[i].on; e.target.classList.toggle('on'); ch.draw(); };

/* ---------- MiniGPT ---------- */
const W = 'le modèle apprend à écrire un mot après l’autre en regardant ce qui précède et choisit le plus probable'.split(' ');
const fake = (T, n) => { let i = 0; return Array.from({length: n}, () => W[rnd() < T / 2 ? Math.floor(rnd() * W.length) : i++ % W.length]).join(' ') + '.'; };
$('#g-t').oninput = e => $('#g-tv').textContent = e.target.value;
$('#g-l').oninput = e => $('#g-lv').textContent = e.target.value;
$('#g-run').onclick = async () => {
  const prompt = $('#g-in').value, T = +$('#g-t').value, len = +$('#g-l').value;
  const r = await call('/generate/gpt', {prompt, max_tokens: len, temperature: T}, () => ({text: prompt + ' ' + fake(T, Math.round(len / 4))}));
  const el = document.createElement('article'); el.className = 'gen'; el.innerHTML = `<small>Température ${T} · ${len} tokens</small><p></p>`;
  const box = $('#g-out'); box.prepend(el); while (box.children.length > 3) box.lastChild.remove();
  const p = el.querySelector('p'); let i = 0;
  const id = setInterval(() => { p.textContent = r.text.slice(0, ++i); if (i >= r.text.length) clearInterval(id); }, 16);
};

/* ---------- MiniBERT ---------- */
$('#b-run').onclick = async () => {
  const text = $('#b-in').value, out = $('#b-out');
  if (!text.includes('[MASK]')) { out.innerHTML = '<p class="mut">Ajoutez [MASK] à la place du mot à deviner.</p>'; return; }
  const r = await call('/fill/bert', {text, top_k: 3}, () => {
    const s = [.5, .3, .12].map(v => v * (.8 + rnd() * .4)), z = s.reduce((a, b) => a + b) + .08;
    return {predictions: ['canapé', 'lit', 'sol'].map((token, i) => ({token, score: s[i] / z}))};
  });
  const [a, b] = text.split('[MASK]');
  out.innerHTML = '<p class="fill"></p>' + r.predictions.slice(0, 3).map(p => `<button class="cand" data-t="${esc(p.token)}"><span>${esc(p.token)}</span><i data-w="${p.score * 100}"></i><b>${Math.round(p.score * 100)} %</b></button>`).join('');
  const pick = t => {
    out.querySelector('.fill').innerHTML = esc(a) + `<mark>${esc(t)}</mark>` + esc(b.split('[MASK]').join('…'));
    $$('.cand').forEach(c => c.classList.toggle('on', c.dataset.t === t));
  };
  pick(r.predictions[0].token);
  out.onclick = e => { const c = e.target.closest('.cand'); if (c) pick(c.dataset.t); };
  requestAnimationFrame(() => $$('.cand i').forEach(i => i.style.width = i.dataset.w + '%'));
};

/* ---------- Architecture : pile 3D + matrice d’attention ---------- */
let am = 'energy', head = 0, angle = 30, drag = null;
const raw = (h, i, j) => [-Math.abs(i - j) * 1.6, j === i - 1 ? 3 : -Math.abs(i - j) * .3, j < 2 ? 2.5 : 0, (i + j) % 3 === 0 ? 2 : 0][h];
$('#heads').innerHTML = [0, 1, 2, 3].map(h => `<button data-h="${h}" class="${h ? '' : 'on'}">Tête ${h + 1}</button>`).join('');
function arch() {
  const m = M[am], n = m.tok.length;
  $$('#a-seg button').forEach(b => b.classList.toggle('on', b.dataset.m === am));
  $('#stack').innerHTML = m.layers.map((_, i) => `<div class="layer" style="--i:${i}"></div>`).join('');
  $('#legend').innerHTML = m.layers.map(l => `<li>${l}</li>`).join('');
  $('#a-note').textContent = m.note;
  let html = '<span></span>' + m.tok.map(t => `<span class="cl">${t}</span>`).join('');
  for (let i = 0; i < n; i++) {
    const e = m.tok.map((_, j) => m.causal && j > i ? 0 : Math.exp(raw(head, i, j))), s = e.reduce((a, b) => a + b);
    html += `<span class="rl">${m.tok[i]}</span>` + e.map(v => `<span style="background:rgba(183,211,168,${(v / s * .95 + .03).toFixed(2)})"></span>`).join('');
  }
  $('#heat').innerHTML = html;
}
$('#a-seg').onclick = e => { if (e.target.dataset.m) { am = e.target.dataset.m; arch(); } };
$('#heads').onclick = e => { if (e.target.dataset.h) { head = +e.target.dataset.h; $$('#heads button').forEach(b => b.classList.toggle('on', b === e.target)); arch(); } };
$('#heat').onmouseover = e => {
  const cs = [...$('#heat').children], k = cs.indexOf(e.target), w = M[am].tok.length + 1, row = Math.floor(k / w);
  cs.forEach((c, i) => c.classList.toggle('hot', row > 0 && Math.floor(i / w) === row && i % w > 0));
};
const scene = $('#scene');
scene.onpointerdown = e => { drag = e.clientX; scene.setPointerCapture(e.pointerId); };
scene.onpointermove = e => { if (drag !== null) { angle += (e.clientX - drag) * .6; drag = e.clientX; } };
scene.onpointerup = () => drag = null;
let hl = 0; setInterval(() => { hl++; $$('#stack .layer,#legend li').forEach((el, i) => el.classList.toggle('on', i % M[am].layers.length === hl % M[am].layers.length)); }, 900);
(function spin() {
  if (!$('#arch').hidden) { if (drag === null && !reduce) angle += .25; $('#stack').style.setProperty('--rz', angle + 'deg'); }
  requestAnimationFrame(spin);
})();

live(false); route();