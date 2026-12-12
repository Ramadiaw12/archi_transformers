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

/* ---------- Hero : perceptron multicouche (MLP) animé ---------- */
(() => {
  const c = $('#hero'), g = c.getContext('2d');
  const S = [4, 6, 6, 5, 3], L = S.length, names = ['Entrée', 'Cachée 1', 'Cachée 2', 'Cachée 3', 'Sortie'];
  let W, H, t = 0, gap = 50;
  const fit = () => {
    const d = devicePixelRatio || 1;
    W = c.clientWidth; H = c.clientHeight;
    c.width = W * d; c.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
  };
  addEventListener('resize', fit); fit();
  const hash = (a, b, k) => { const v = Math.sin(a * 127.1 + b * 311.7 + k * 74.7) * 43758.5; return v - Math.floor(v); };
  const lerp = (a, b, p) => a + (b - a) * p;

  function layout(ry) {
    const wide = W > 900, cx = W * (wide ? .7 : .5), span = Math.min(W * (wide ? .46 : .82), 620);
    gap = Math.min(H * (wide ? .095 : .1), 52);
    return S.map((n, l) => Array.from({length: n}, (_, i) => {
      const dx = (l / (L - 1) - .5) * span, z = dx * Math.sin(ry), s = 800 / (800 - z);
      return {x: cx + dx * Math.cos(ry) * s, y: H / 2 + (i - (n - 1) / 2) * gap * s, s};
    }));
  }
  function draw() {
    t += .012; g.clearRect(0, 0, W, H);
    const P = layout(Math.sin(t * .5) * .38), k = t * 1.1;
    const ph = k % (L + 1), cyc = Math.floor(k / (L + 1));
    const act = (l, i) => Math.max(0, 1 - Math.abs(ph - l)) * (.4 + .6 * hash(l, i, cyc));

    g.lineWidth = 1;
    for (let l = 0; l < L - 1; l++) P[l].forEach((a, i) => P[l + 1].forEach((b, j) => {
      g.strokeStyle = 'rgba(255,255,255,.09)';
      g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
      const on = act(l, i);
      if (on > .12 && ph >= l && ph <= l + 1.1 && hash(l * 10 + i, j, cyc) > .3) {
        g.strokeStyle = `rgba(168,240,184,${on * .55})`;
        g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
        const p = Math.min(1, ph - l);
        g.fillStyle = `rgba(210,255,222,${on})`;
        g.beginPath(); g.arc(lerp(a.x, b.x, p), lerp(a.y, b.y, p), 2.4 * a.s, 0, 7); g.fill();
      }
    }));
    P.forEach((layer, l) => {
      layer.forEach((n, i) => {
        const a = act(l, i);
        g.shadowColor = '#a8f0b8'; g.shadowBlur = 22 * a;
        g.fillStyle = `rgba(168,240,184,${.08 + a * .92})`;
        g.strokeStyle = `rgba(255,255,255,${.35 + a * .5})`; g.lineWidth = 1.3;
        g.beginPath(); g.arc(n.x, n.y, (6 + a * 3) * n.s, 0, 7); g.fill(); g.stroke();
      });
      g.shadowBlur = 0;
      g.fillStyle = 'rgba(255,255,255,.5)'; g.font = `${W < 560 ? 9 : 12}px Figtree,sans-serif`; g.textAlign = 'center';
      g.fillText(names[l], layer[0].x, H / 2 + gap * 3.7);
    });
    if (!reduce) requestAnimationFrame(draw);
  }
  draw();
})();

/* ---------- Modèles ---------- */
const M = {
  energy: {
    color: '#a8f0b8', name: 'EnergyTransformer', panel: 'energy',
    desc: 'Un encodeur Transformer qui lit l’historique de consommation et prévoit les heures suivantes. L’attention repère les cycles : le matin, le soir, la semaine.',
    specs: ['Régression', 'Encodeur seul', 'Série temporelle', 'MAE / RMSE'],
    layers: ['Projection des mesures', 'Encodage positionnel', 'Auto-attention multi-têtes', 'Réseau feed-forward', 'Tête de régression']
  },
  gpt: {
    color: '#8fe6a6', name: 'MiniGPT', panel: 'gpt',
    desc: 'Un décodeur qui écrit mot après mot. Le masque causal l’empêche de regarder l’avenir : chaque position ne voit que ce qui précède.',
    specs: ['Génération autoregressive', 'Décodeur seul', 'Masque causal', 'Perplexité'],
    layers: ['Embedding des tokens', 'Embedding de position', 'Attention masquée', 'Réseau feed-forward', 'Tête de langage']
  },
  bert: {
    color: '#c2f5cf', name: 'MiniBERT', panel: 'bert',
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
    g.fillStyle = '#a8f0b822'; g.fillRect(X(hist.length - 1), 0, W, H);
    line(hist, 0, '#cfd8d2', []);
    line([hist[hist.length - 1]].concat(res.forecast.slice(0, Math.ceil(24 * p))), hist.length - 1, '#a8f0b8', [6, 5]);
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
    html += `<span class="rl">${toks[i]}</span>` + e.map(v => `<span style="background:rgba(168,240,184,${(v / s * .95 + .03).toFixed(2)})"></span>`).join('');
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