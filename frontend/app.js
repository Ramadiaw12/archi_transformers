const $ = s => document.querySelector(s);
const API = 'http://localhost:8000';           // adresse de votre FastAPI
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- Appel API avec repli en mode démo ---------- */
async function call(path, body, mock) {
  const st = $('#status');
  try {
    const r = await fetch(API + path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!r.ok) throw new Error(r.status);
    st.textContent = 'API connectée'; st.classList.add('live');
    return await r.json();
  } catch {
    st.textContent = 'mode démo'; st.classList.remove('live');
    return mock();
  }
}

/* ---------- Hero : cylindre 3D de neurones avec liens d’attention ---------- */
(() => {
  const c = $('#hero'), g = c.getContext('2d');
  const L = 5, K = 7, nodes = [];
  for (let l = 0; l < L; l++) for (let i = 0; i < K; i++) {
    const a = i / K * Math.PI * 2 + l * .25;
    nodes.push({l, i, x: Math.cos(a) * 170, y: (l - 2) * 90, z: Math.sin(a) * 170});
  }
  let W, H, ry = 0, tx = 0, mx = 0, t = 0;
  const fit = () => {
    const d = devicePixelRatio || 1;
    W = c.clientWidth; H = c.clientHeight;
    c.width = W * d; c.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
  };
  addEventListener('resize', fit); fit();
  addEventListener('pointermove', e => mx = e.clientX / innerWidth - .5);

  const proj = n => {
    const cs = Math.cos(ry), sn = Math.sin(ry), tilt = .35;
    const x = n.x * cs - n.z * sn, z = n.x * sn + n.z * cs;
    const y = n.y * Math.cos(tilt) - z * Math.sin(tilt), zz = n.y * Math.sin(tilt) + z * Math.cos(tilt);
    const s = 600 / (600 + zz);
    return {x: W * (W > 900 ? .72 : .5) + x * s, y: H / 2 + y * s, s, z: zz};
  };
  function draw() {
    t += .012; ry += .004 + (mx - tx) * .002; tx = mx;
    g.clearRect(0, 0, W, H);
    const P = nodes.map(proj);
    for (const n of nodes) if (n.l < L - 1) for (let j = 0; j < K; j++) {
      const m = nodes[(n.l + 1) * K + j];
      const w = (Math.sin(t * 2 + n.i * 1.7 + j * 2.3 + n.l) + 1) / 2;
      if (w < .72) continue;
      const a = P[nodes.indexOf(n)], b = P[(n.l + 1) * K + j];
      g.strokeStyle = `hsla(${190 + n.l * 28},90%,65%,${(w - .72) * 2.2 * Math.min(a.s, b.s)})`;
      g.lineWidth = 1.4 * a.s;
      g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
    }
    nodes.map((n, k) => [n, P[k]]).sort((p, q) => q[1].z - p[1].z).forEach(([n, p]) => {
      g.fillStyle = `hsl(${190 + n.l * 28},90%,${60 + p.s * 10}%)`;
      g.globalAlpha = Math.min(1, .35 + p.s * .5);
      g.beginPath(); g.arc(p.x, p.y, 4.5 * p.s, 0, 7); g.fill();
    });
    g.globalAlpha = 1;
    if (!reduce) requestAnimationFrame(draw);
  }
  draw();
})();

/* ---------- Modèles ---------- */
const M = {
  energy: {
    color: '#ffb454', name: 'EnergyTransformer', panel: 'energy',
    desc: 'Un encodeur Transformer qui lit l’historique de consommation et prévoit les heures suivantes. L’attention repère les cycles : le matin, le soir, la semaine.',
    specs: ['Régression', 'Encodeur seul', 'Série temporelle', 'MAE / RMSE'],
    layers: ['Projection des mesures', 'Encodage positionnel', 'Auto-attention multi-têtes', 'Réseau feed-forward', 'Tête de régression']
  },
  gpt: {
    color: '#b794ff', name: 'MiniGPT', panel: 'gpt',
    desc: 'Un décodeur qui écrit mot après mot. Le masque causal l’empêche de regarder l’avenir : chaque position ne voit que ce qui précède.',
    specs: ['Génération autoregressive', 'Décodeur seul', 'Masque causal', 'Perplexité'],
    layers: ['Embedding des tokens', 'Embedding de position', 'Attention masquée', 'Réseau feed-forward', 'Tête de langage']
  },
  bert: {
    color: '#5ee1ff', name: 'MiniBERT', panel: 'bert',
    desc: 'Un encodeur bidirectionnel entraîné à deviner les mots masqués. Chaque mot regarde à la fois sa gauche et sa droite pour retrouver le sens.',
    specs: ['Mots masqués (MLM)', 'Encodeur seul', 'Attention bidirectionnelle', 'Top-k'],
    layers: ['Embedding des tokens', 'Position et segment', 'Attention bidirectionnelle', 'Réseau feed-forward', 'Tête MLM']
  }
};
let cur = 'energy', hl = 0, angle = 30, drag = null;

function select(k) {
  cur = k; const m = M[k];
  document.body.style.setProperty('--c', m.color);
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.m === k));
  document.querySelectorAll('.play').forEach(p => p.hidden = p.dataset.p !== m.panel);
  $('#m-title').textContent = m.name; $('#m-desc').textContent = m.desc;
  $('#m-specs').innerHTML = m.specs.map(s => `<li>${s}</li>`).join('');
  $('#stack').innerHTML = m.layers.map((_, i) => `<div class="layer" style="--i:${i}"></div>`).join('');
  $('#legend').innerHTML = m.layers.map(n => `<li>${n}</li>`).join('');
  hl = 0; pulse();
}
function pulse() {
  document.querySelectorAll('.layer,.legend li').forEach((e, i, a) => e.classList.toggle('on', i % M[cur].layers.length === hl));
}
setInterval(() => { hl = (hl + 1) % M[cur].layers.length; pulse(); }, 900);
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => select(b.dataset.m));

/* rotation de la pile 3D : auto + glisser */
const stack = $('#stack'), scene = $('#scene');
scene.onpointerdown = e => { drag = e.clientX; scene.setPointerCapture(e.pointerId); };
scene.onpointermove = e => { if (drag !== null) { angle += (e.clientX - drag) * .6; drag = e.clientX; } };
scene.onpointerup = () => drag = null;
(function spin() {
  if (drag === null && !reduce) angle += .25;
  stack.style.setProperty('--rz', angle + 'deg');
  requestAnimationFrame(spin);
})();

/* ---------- EnergyTransformer ---------- */
const series = n => Array.from({length: n}, (_, t) => 50 + 20 * Math.sin(2 * Math.PI * t / 24) + 8 * Math.sin(2 * Math.PI * t / 168) + (Math.random() - .5) * 5);
$('#run-energy').onclick = async () => {
  const hist = series(72);
  const res = await call('/predict/energy', {series: hist, horizon: 24}, () => ({
    forecast: Array.from({length: 24}, (_, k) => 50 + 20 * Math.sin(2 * Math.PI * (72 + k) / 24) + 8 * Math.sin(2 * Math.PI * (72 + k) / 168) + (Math.random() - .5) * 2)
  }));
  const c = $('#chart'), g = c.getContext('2d'), W = c.width, H = c.height, all = hist.concat(res.forecast);
  const lo = Math.min(...all) - 5, hi = Math.max(...all) + 5, X = i => i / (all.length - 1) * (W - 20) + 10, Y = v => H - 15 - (v - lo) / (hi - lo) * (H - 30);
  const line = (a, off, col, dash) => { g.beginPath(); g.setLineDash(dash); g.strokeStyle = col; g.lineWidth = 2.5; a.forEach((v, i) => i ? g.lineTo(X(i + off), Y(v)) : g.moveTo(X(i + off), Y(v))); g.stroke(); };
  let p = 0;
  (function anim() {
    p = Math.min(1, p + .05);
    g.clearRect(0, 0, W, H);
    g.fillStyle = '#ffb45414'; g.fillRect(X(hist.length - 1), 0, W, H);
    line(hist, 0, '#8f95b8', []);
    line([hist[hist.length - 1]].concat(res.forecast.slice(0, Math.ceil(24 * p))), hist.length - 1, '#ffb454', [6, 5]);
    if (p < 1) requestAnimationFrame(anim);
  })();
};

/* ---------- MiniGPT ---------- */
$('#gpt-t').oninput = e => $('#t-val').textContent = e.target.value;
$('#run-gpt').onclick = async () => {
  const prompt = $('#gpt-in').value, out = $('#gpt-out');
  out.textContent = '…';
  const res = await call('/generate/gpt', {prompt, max_tokens: 80, temperature: +$('#gpt-t').value},
    () => ({text: prompt + ' un petit modèle qui apprenait à écrire, un mot après l’autre, en regardant ce qui précède.'}));
  out.textContent = '';
  const txt = res.text; let i = 0;
  const id = setInterval(() => { out.textContent = txt.slice(0, ++i); if (i >= txt.length) clearInterval(id); }, 22);
};

/* ---------- MiniBERT ---------- */
$('#run-bert').onclick = async () => {
  const res = await call('/fill/bert', {text: $('#bert-in').value, top_k: 5}, () => ({
    predictions: [['canapé', .46], ['lit', .27], ['sol', .14], ['toit', .08], ['tapis', .05]].map(([token, score]) => ({token, score}))
  }));
  $('#bert-out').innerHTML = res.predictions.map(p => `<div class="bar"><span>${p.token}</span><i data-w="${p.score * 100}"></i><span>${Math.round(p.score * 100)} %</span></div>`).join('');
  requestAnimationFrame(() => document.querySelectorAll('.bar i').forEach(i => i.style.width = i.dataset.w + '%'));
};

/* ---------- Carte d’attention ---------- */
const toks = ['Le', 'chat', 'dort', 'sur', 'le', 'canapé', 'du', 'salon'], n = toks.length;
const raw = (h, i, j) => [
  -Math.abs(i - j) * 1.6,                     // tête locale
  j === i - 1 ? 3 : -Math.abs(i - j) * .3,    // mot précédent
  j === 0 || j === 1 ? 2.5 : 0,               // sujet de la phrase
  (i + j) % 3 === 0 ? 2 : 0                   // motif diffus
][h];
let head = 0;
$('#heads').innerHTML = [0, 1, 2, 3].map(h => `<button class="${h ? '' : 'on'}" data-h="${h}">Tête ${h + 1}</button>`).join('');
function heat() {
  const causal = $('#causal').checked;
  let html = '<span></span>' + toks.map(t => `<span class="cl">${t}</span>`).join('');
  for (let i = 0; i < n; i++) {
    const e = toks.map((_, j) => causal && j > i ? 0 : Math.exp(raw(head, i, j))), s = e.reduce((a, b) => a + b);
    html += `<span class="rl">${toks[i]}</span>` + e.map(v => `<span style="background:rgba(94,225,255,${(v / s * .95 + .03).toFixed(2)})"></span>`).join('');
  }
  $('#heat').innerHTML = html;
}
$('#heads').onclick = e => { if (e.target.dataset.h) { head = +e.target.dataset.h; document.querySelectorAll('#heads button').forEach(b => b.classList.toggle('on', b === e.target)); heat(); } };
$('#causal').onchange = heat;
$('#heat').onmouseover = e => {
  const k = [...$('#heat').children].indexOf(e.target), row = Math.floor(k / (n + 1));
  [...$('#heat').children].forEach((c, i) => c.classList.toggle('hot', row > 0 && Math.floor(i / (n + 1)) === row && i % (n + 1) > 0));
};
heat(); select('energy');