/* FastBio front end. Plain JS, one canvas for the run, DOM for type. */
(() => {
'use strict';
const $ = s => document.querySelector(s);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = t => 1 - Math.pow(1 - t, 3);
const fmt = n => Math.round(n).toLocaleString('en-US');
const f1 = n => n < 100 && n % 1 ? n.toFixed(1) : fmt(n);
const rng = a => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const EO = '#E2457E', HE = '#3F2B96', INK = '#17131F', PAPER = '#FAF7F1';
const X = '<i>×</i>', PV = 232;

/* ---------- data ---------- */
const KERNELS = [
  ['Pathology', 'Tumor Region Detection', 6.3, 'SSIM 1.0000'],
  ['Pathology', 'Stain Normalization', 3.1, 'SSIM 0.9998'],
  ['Pathology', 'Whole-Slide Aggregation', 4.2, 'AUC 0.961 = 0.961'],
  ['Clinical', 'Vitals Deterioration Prediction', 35.7, 'AUROC 0.873 = 0.873'],
  ['Clinical', 'Irregular Vitals Imputation', 5.2, 'AUROC 0.851 = 0.851'],
  ['Genomics', 'Genome Assembly Graph', 3.9, 'contigs 94 = 94'],
  ['Genomics', 'Read Alignment', 4.4, '1M / 1M scores exact'],
  ['Genomics', 'Antibiotic Resistance Gene Search', 6.1, '50 / 50 isolates'],
  ['Protein', 'Protein Language Model Attention', 4.8, 'cosine 0.99998'],
  ['Protein', 'Protein Structure Pair Update', 4.9, 'pLDDT 87.4 = 87.4'],
];
const GPUS = {
  a100: { vendor: 'NVIDIA', name: 'A100 80GB', arch: 'sm_80', target: 'NVIDIA A100 80GB · CUDA sm_80' },
  h100: { vendor: 'NVIDIA', name: 'H100 80GB', arch: 'sm_90', target: 'NVIDIA H100 80GB · CUDA sm_90' },
  mi300x: { vendor: 'AMD', name: 'MI300X', arch: 'gfx942', target: 'AMD MI300X · gfx942 · ROCm 6.2' },
  a4000: { vendor: 'NVIDIA', name: 'RTX A4000', arch: 'sm_86', target: 'NVIDIA RTX A4000 16GB · CUDA sm_86', live: true },
};
const WL = {
  tumor: {
    name: 'Tumor detection', sub: 'MahmoodLab/UNI, ViT-L/16', x: 6.3, T: 4820, t: 760, wall: 4820,
    unit: ['slide', 'slides'], fires: [0, 1, 2], pyCount: 81792, repeats: 24, blocks: [.07, .25, .2, .22, .15, .11],
    tick: 1, tickLabel: i => 'slide ' + i, axnote: w => `${w.T.toFixed(1)} s per whole slide, shown compressed to 6 s`,
    py: s => [fmt(81792 * s.wl.B * s.p) + ' kernel launches', s.sim.toFixed(1) + ' s'],
    fb: s => ['6 fused kernels per batch', s.wl.t.toFixed(1) + ' s per slide'],
    clock: s => [s.sim.toFixed(1), 's'],
    line: w => `<em class="eo">${w.T.toFixed(1)} s</em> becomes <em class="he">${w.t.toFixed(1)} s</em> per whole slide.`,
    checks: [['Mask SSIM', '1.0000'], ['Flagged patches', '144 / 144 <i>identical</i>'], ['Max output diff', '1.2e-3']],
  },
  icu: {
    name: 'ICU early warning', sub: 'GRU, 64 beds, 288 timesteps', x: 35.7, T: 805, t: 23, wall: 4830,
    unit: ['ward pass', 'ward passes'], fires: [3, 4], pyCount: 57600, repeats: 288, blocks: [.34, .66],
    tick: 5, tickLabel: i => 'pass ' + i, axnote: w => fmt(w.T) + ' ms on the clock, shown at one sixth speed',
    py: s => [fmt(s.sim) + ' ms', '288 timesteps, one by one'],
    fb: s => [f1(s.wl.t) + ' ms per pass', '288 timesteps, fused'],
    clock: s => [fmt(s.sim), 'ms'],
    line: w => `<em class="eo">${fmt(w.T)} ms</em> becomes <em class="he">${f1(w.t)} ms</em> for the whole ward.`,
    checks: [['AUROC', '0.873 = 0.873'], ['Alerts', '7 / 7 <i>identical</i>'], ['Max risk diff', '8.0e-4']],
  },
  genome: {
    name: 'Genome assembly', sub: '2.1M paired reads', x: 3.9, T: 3.9, t: 1, wall: 5000,
    unit: ['assembly', 'assemblies'], fires: [5, 6, 7], pyCount: 70000, repeats: 14, blocks: [.3, .22, .2, .28],
    tick: 1, tickLabel: i => 'assembly ' + i, axnote: w => w.T > 20 ? fmt(w.T) + ' s on the clock, shown compressed to 5 s' : 'One PyTorch assembly, start to finish',
    py: s => s.wl.T > 20 ? [fmt(s.sim) + ' s', Math.round(s.p * 100) + '% assembled'] : [Math.round(s.p * 100) + '% assembled', '2.1M paired reads'],
    fb: s => s.wl.T > 20 ? [fmt(s.wl.t) + ' s per assembly', s.wl.x.toFixed(1) + ' assemblies in the same time'] : [s.wl.x.toFixed(1) + ' assemblies in the same time', '2.1M paired reads'],
    clock: s => s.wl.T > 20 ? [fmt(s.sim), 's'] : [Math.round(s.p * 100), '%'],
    line: w => w.T > 20 ? `<em class="eo">${fmt(w.T)} s</em> becomes <em class="he">${fmt(w.t)} s</em> per assembly.` : `The same assembly, <em class="he">${w.x.toFixed(1)} times</em> sooner.`,
    checks: [['Contigs', '94 = 94'], ['N50', '162.8 kb = 162.8 kb'], ['Resistance genes', '3 / 3 <i>identical</i>']],
  },
};
let ALERTS = [5, 12, 22, 27, 38, 49, 59], WARD = null; // replaced by assets/ward.json (real ICU heart rate)
let GRAPH = (() => { // fallback, replaced by assets/graph.json (real assembly graph)
  const r = rng(94), nodes = [], edges = [];
  let n = 0;
  while (n < 94) {
    const len = Math.min(94 - n, 4 + Math.floor(r() * 9));
    let x = .1 + r() * .8, y = .1 + r() * .8, a = r() * 6.28;
    for (let k = 0; k < len; k++, n++) {
      nodes.push([x, y]); if (k) edges.push([n - 1, n]);
      a += (r() - .5) * 1.4; x = clamp(x + Math.cos(a) * .082, .04, .96); y = clamp(y + Math.sin(a) * .082, .04, .96);
    }
  }
  for (let k = 0; k < 16; k++) { const a = Math.floor(r() * 94); let best = -1, bd = 9; nodes.forEach((p, i) => { const d = Math.hypot(p[0] - nodes[a][0], p[1] - nodes[a][1]); if (Math.abs(i - a) > 3 && d < bd) { bd = d; best = i; } }); if (bd < .2) edges.push([a, best]); }
  return { nodes, edges, amr: [9, 41, 77] };
})();

/* ---------- supported models: the library's catalog ---------- */
const MODELS = [
  ['Pathology', [['MahmoodLab/UNI', 'ViT-L/16', 6.3, [0]], ['Prov-GigaPath', 'ViT-g, 1.1B', 5.4, [0]], ['Paige Virchow2', 'ViT-H', 5.9, [0]], ['CLAM', 'gated attention MIL', 4.2, [1, 2]]]],
  ['Clinical', [['ICU Early Warning', 'GRU, 2 layers', 35.7, [3]], ['GRU-D', 'MIMIC-IV', 5.2, [4]]]],
  ['Genomics', [['Isolate Assembler', 'de Bruijn, k=31', 3.9, [5, 6]], ['AMR Scanner', 'CARD database, k=21', 6.1, [7]]]],
  ['Protein', [['ESM-2 650M', 'protein language model', 4.8, [8]], ['ESM-2 3B', 'protein language model', 4.1, [8]], ['ESMFold', 'structure prediction', 4.4, [8, 9]], ['OpenFold', 'structure prediction', 3.2, [9]]]],
];
function buildCatalog() {
  el('catalog').innerHTML = MODELS.map(([area, ms]) => `<div class="sa"><span>${area}<i>${ms.length} model${ms.length > 1 ? 's' : ''}</i></span>${ms.map(m =>
    `<div class="sm"><b>${m[0]}</b><strong>${m[2].toFixed(1)}${X}</strong><em>${m[1]}</em><ul>${m[3].map(k => `<li>${KERNELS[k][1]}</li>`).join('')}</ul></div>`).join('')}
    <div class="skb"><span>Kernels<i>output check vs PyTorch</i></span>${KERNELS.filter(k => k[0] === area).map(k => `<div class="sk"><b>${k[1]}</b><strong>${k[2].toFixed(1)}${X}</strong><em>${k[3]}</em></div>`).join('')}</div></div>`).join('');
}
function toggleModels(open) { const s = el('sheet'); open = open ?? !s.classList.contains('open'); s.classList.toggle('open', open); if (open) { toggleCost(false); toggleDrawer(false); window.fastbio && window.fastbio.tour && window.fastbio.tour.close(); } }

/* ---------- cost calculator: price and days are fixed, the rest is the customer's ---------- */
const CW = { tumor: ['Tumor', 'Slides a day', 'whole slides', 'slide', 'slides', 1e5], icu: ['ICU', 'Monitored beds', 'beds', 'ward run', 'beds', 5e4], genome: ['Genome', 'Isolates a day', 'assemblies', 'assembly', 'isolates', 2e4] };
const PERSONA = {
  tumor: [['Hospital lab', 300], ['Cancer centre', 1500], ['Diagnostic chain', 15000]],
  icu: [['Hospital', 200], ['City network', 2000], ['State network', 20000]],
  genome: [['Research lab', 20], ['Public-health lab', 200], ['National surveillance', 2000]],
};
const EVERY = [[15, '15 s'], [60, '1 min'], [300, '5 min']];
const CGS = ['a4000', 'a100', 'h100', 'mi300x'], DAYS = 365;
const CC = { w: 'tumor', g: 'a4000', years: 1, every: 60 };
const inr = n => '₹' + Math.round(n).toLocaleString('en-IN');
const lakhs = v => v >= 100 ? [(v / 100).toFixed(2), 'crore'] : [v < 1 ? v.toFixed(2) : v.toFixed(1), 'lakh'];
const secs = (w, v) => w === 'icu' ? (v < 0.1 ? (v * 1000).toFixed(1) : fmt(Math.round(v * 1000))) + ' ms' : (v < 1000 && v % 1 ? v.toFixed(2) : fmt(Math.round(v))) + ' s';
const h1d = h => h < 10 ? h.toFixed(1) : fmt(h), h1w = h => h < 1000 ? h.toFixed(1) : fmt(h);
const toR = (w, n) => Math.round(Math.log10(Math.max(1, n)) / Math.log10(CW[w][5]) * 1000), fromR = (w, r) => { const v = Math.pow(CW[w][5], r / 1000), p = Math.pow(10, Math.max(0, Math.floor(Math.log10(v)) - 1)); return Math.max(1, Math.round(v / p) * p); };
function toggleCost(open) {
  const s = el('cost'); open = open ?? !s.classList.contains('open'); s.classList.toggle('open', open);
  if (open) { toggleModels(false); toggleDrawer(false); window.fastbio && window.fastbio.tour && window.fastbio.tour.close(); CC.w = S.wl; CC.g = S.gpu; buildCost(true); }
  else { document.activeElement && document.activeElement.blur(); if (WL[S.wl].r) { const wl = WL[S.wl]; wl.d = atScale(S.wl, runsFor(S.gpu, S.wl).src, wl.r); buildWorld(); if (S.clock >= 0) draw(); } }
}
function calcFor(g, w, N) {
  const { src, runs } = runsFor(g, w), m = medianRun(runs), d = atScale(w, src, m, N, w === 'icu' ? CC.every : 60);
  return { ...d, m, x: m[0] / m[1], saved: (d.day0 - d.day1) * DAYS * CC.years };
}
function buildCost(fill) {
  const { w, g } = CC, N = BENCH.scale[w], src = runsFor(g, w).src, Y = CC.years;
  el('cW').innerHTML = Object.keys(CW).map(k => `<button type="button" data-w="${k}" class="${k === w ? 'on' : ''}">${CW[k][0]}</button>`).join('');
  el('cG').innerHTML = CGS.map(k => `<button type="button" data-g="${k}" class="${k === g ? 'on' : ''}">${GPUS[k].name.replace(' 80GB', '')}</button>`).join('');
  el('cFix').textContent = `₹${src.price_inr_per_hr} per GPU hour${src.price_source ? ', ' + src.price_source : ''}`;
  el('cchips').innerHTML = PERSONA[w].map(([n, v]) => `<button type="button" data-n="${v}" class="${N === v ? 'on' : ''}"><b>${n}</b><i>${fmt(v)} ${CW[w][4]}</i></button>`).join('');
  el('cNl').textContent = CW[w][1]; el('cNu').textContent = CW[w][2];
  if (fill || document.activeElement !== el('cN')) el('cN').value = N;
  if (document.activeElement !== el('cR')) el('cR').value = toR(w, N);
  el('cEveryF').hidden = w !== 'icu';
  el('cE').innerHTML = EVERY.map(([v, l]) => `<button type="button" data-e="${v}" class="${CC.every === v ? 'on' : ''}">${l}</button>`).join('');
  el('cY').innerHTML = [1, 3, 5].map(v => `<button type="button" data-y="${v}" class="${Y === v ? 'on' : ''}">${v} year${v > 1 ? 's' : ''}</button>`).join('');
  const d = calcFor(g, w, N), yr = Y > 1 ? `${Y} years` : 'a year', [sv, su] = lakhs(d.saved / 1e5), [c0, u0] = lakhs(d.day0 * DAYS * Y / 1e5), [c1, u1] = lakhs(d.day1 * DAYS * Y / 1e5);
  const B = BENCH.tile_batches_per_slide || 11, unit = CW[w][3], more = Math.round(N * d.x);
  const step1 = w === 'tumor' ? `${fmt(d.m[0])} ms × ${B} = <span class="p">${secs(w, d.sec[0])}</span>   ${fmt(d.m[1])} ms × ${B} = <span class="f">${secs(w, d.sec[1])}</span>`
    : `<span class="p">${secs(w, d.sec[0])}</span>   <span class="f">${secs(w, d.sec[1])}</span>`;
  const jobs = w === 'icu' ? `${fmt(N)} ÷ 64 × ${fmt(86400 / CC.every)} scores a day = ${fmt(d.jobs)} runs` : `${fmt(N)} ${CW[w][4]}`;
  el('cres').innerHTML = `<span class="lab">Saved ${Y > 1 ? 'over ' + yr : 'a year'}, ${src.label}</span>
    <div class="money"><span class="rs">₹</span>${sv}<small>${su}</small></div>
    <div class="csub">GPU bill ${Y > 1 ? 'over ' + yr : 'a year'}: <span class="eo">₹${c0} ${u0}</span> with PyTorch becomes <span class="he">₹${c1} ${u1}</span> with FastBio.</div>
    <div class="cst">
      <div><span class="lab">GPU time a day</span><b><span class="eo">${h1d(d.h0)}</span> → <span class="he">${h1d(d.h1)}</span> <small>h</small></b></div>
      <div><span class="lab">GPUs to keep up</span><b><span class="eo">${Math.ceil(d.h0 / 24 - 1e-9)}</span> → <span class="he">${Math.ceil(d.h1 / 24 - 1e-9)}</span></b></div>
      <div><span class="lab">Same GPU bill, FastBio handles</span><b>${fmt(more)} <small>${CW[w][4]}${w === 'icu' ? '' : ' a day'}</small></b></div>
    </div>
    <div class="cwk">
      <div><span class="k">Time per ${unit}   </span>${step1}   <span class="k">(${d.x.toFixed(1)}x)</span></div>
      <div><span class="k">Jobs a day       </span>${jobs}</div>
      <div><span class="k">GPU hours a day  </span>${fmt(d.jobs)} × ${secs(w, d.sec[0])} ÷ 3,600 = <span class="p">${h1w(d.h0)} h</span>   FastBio <span class="f">${h1w(d.h1)} h</span></div>
      <div><span class="k">Cost a day       </span>${h1w(d.h0)} × ₹${d.price} = <span class="p">${inr(d.day0)}</span>   FastBio <span class="f">${inr(d.day1)}</span></div>
      <div><span class="k">Saved            </span>(${inr(d.day0)} − ${inr(d.day1)}) × 365${Y > 1 ? ' × ' + Y : ''} = <span class="r">${inr(d.saved)}</span></div>
    </div>
    <div class="coth"><span>Same need,<br>other GPUs</span>${CGS.map(k => { const o = calcFor(k, w, N), [a, u] = lakhs(o.saved / 1e5); return `<div class="${k === g ? 'on' : ''}">${GPUS[k].name.replace(' 80GB', '')} · ₹${runsFor(k, w).src.price_inr_per_hr}/hr<b>₹${a} ${u}</b></div>`; }).join('')}</div>`;
}
/* ---------- recorded runs: every number below is computed from one measured run on one GPU ---------- */
let BENCH = { scale: { tumor: 1500, icu: 2000, genome: 200 }, gpus: { a4000: { label: 'A4000', price_inr_per_hr: 45, runs: { tumor: [[4820, 760]], icu: [[805, 22.55]], genome: [[3.9, 1]] } } } };
const WORDS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(' ');
const word = (n, cap, digits) => { const w = digits ? String(n) : WORDS[n] || String(n); return cap ? w[0].toUpperCase() + w.slice(1) : w; };
function runsFor(gpu, w) { const own = BENCH.gpus[gpu], has = own && own.runs && own.runs[w] && own.runs[w].length; const src = has ? own : BENCH.gpus.a4000; return { src, runs: src.runs[w].slice().sort((a, b) => a[0] / a[1] - b[0] / b[1]) }; }
const med = a => { a = a.slice().sort((x, y) => x - y); const n = a.length; return n % 2 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2; };
const medianRun = runs => [med(runs.map(r => r[0])), med(runs.map(r => r[1]))]; // same as the workbook's Median row
const medianX = (gpu, w) => { const m = medianRun(runsFor(gpu, w).runs); return m[0] / m[1]; };
function pickRun(random) {
  const wl = WL[S.wl], { src, runs } = runsFor(S.gpu, S.wl);
  const r = random ? runs[Math.floor(Math.random() * runs.length)] : medianRun(runs);
  wl.T = r[0]; wl.t = r[1]; wl.x = r[0] / r[1];
  wl.wall = S.wl === 'icu' ? wl.T * 6 : 5000;
  if (S.wl === 'tumor') { // runs are ms per tile batch; a whole slide is B tile batches
    const B = wl.B = BENCH.tile_batches_per_slide || 11;
    wl.T = r[0] * B / 1000; wl.t = r[1] * B / 1000; wl.wall = 6000;      // seconds per whole slide
  }
  wl.r = r; wl.d = atScale(S.wl, src, r);
  wl.n = Math.floor(wl.T / wl.t + 1e-6);
}
// At scale: a day's work on rented GPUs, paid per hour used. r = one recorded run [pytorch, fastbio]
const SCALE0 = { tumor: 1500, icu: 2000, genome: 200 };
function atScale(w, src, r, N, every) {
  N = N || (BENCH.scale || {})[w] || SCALE0[w];
  const B = BENCH.tile_batches_per_slide || 11, price = src.price_inr_per_hr;
  const jobs = w === 'icu' ? N / 64 * 86400 / (every || 60) : N;                                    // icu: 64-bed ward runs, every bed every minute
  const sec = w === 'tumor' ? [r[0] * B / 1000, r[1] * B / 1000] : w === 'icu' ? [r[0] / 1000, r[1] / 1000] : [r[0], r[1]];
  const h0 = jobs * sec[0] / 3600, h1 = jobs * sec[1] / 3600;                        // GPU hours a day
  return { N, jobs, sec, h0, h1, price, label: src.label, day0: price * h0, day1: price * h1, lakh: price ? (h0 - h1) * price * 365 / 1e5 : null };
}
function refreshCopy() { const wl = WL[S.wl]; el('line').innerHTML = wl.line(wl); buildWorld(); }

/* ---------- state ---------- */
const S = { wl: 'tumor', gpu: 'a4000', clock: -1, /* -1 = not run yet */ running: false, t0: 0, wipe: .5, wipeUser: false, parts: [], raf: 0 };
const tissue = new Image(); let FLAGS = []; const VF = {};
const stage = $('#stage'), sg = stage.getContext('2d'), proof = $('#proof'), pg = proof.getContext('2d');
let DPR = 1, G = null, dust = null, dustKey = '';

function layout() {
  DPR = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  const W = stage.clientWidth, H = stage.clientHeight;
  stage.width = Math.round(W * DPR); stage.height = Math.round(H * DPR);
  proof.width = Math.round(PV * DPR); proof.height = Math.round(PV * DPR);
  G = { W, H, lane: 178, axY: 178, axH: 44, fbY: 222, specX: 190, spec: 178, tapeX: 394, tapeW: W - 394 };
}

/* PyTorch tape texture: one mark per kernel launch, laid out as the model's repeating blocks. */
function buildDust() {
  const wl = WL[S.wl], key = [S.wl, G.tapeW, DPR].join();
  if (key === dustKey) return; dustKey = key;
  dust = document.createElement('canvas'); dust.width = Math.round(G.tapeW * DPR); dust.height = Math.round(G.lane * DPR);
  const g = dust.getContext('2d'); g.scale(DPR, DPR); g.fillStyle = EO;
  const r = rng(11), rows = Math.floor(G.lane / 2.5), per = Math.round(wl.pyCount / wl.repeats), bw = G.tapeW / wl.repeats, motif = [];
  for (let i = 0; i < per; i++) {
    let x = r(); if (r() < .62) x = (Math.floor(x * 9) + r() * .3) / 9;
    const row = r() < .45 ? Math.floor(r() * 7) * Math.floor(rows / 7) + Math.floor(r() * r() * 9) : Math.floor(r() * rows);
    motif.push([x, row, .7 + r() * r() * r() * (wl.repeats > 100 ? 2.2 : 9), (wl.repeats > 100 ? .4 : .18) + r() * .6]);
  }
  for (let b = 0; b < wl.repeats; b++) for (const m of motif) {
    g.globalAlpha = m[3] * (.75 + r() * .25);
    g.fillRect((b + m[0]) * bw + (r() - .5) * 1.5, ((m[1] + (r() < .12 ? Math.floor(r() * rows) : 0)) % rows) * 2.5 + .4, m[2], 1.5);
  }
}

/* ---------- specimens ---------- */
function variantFlags(v) {
  if (!VF[v]) { const a = FLAGS.map(f => { const c = f % 24, r = (f / 24) | 0; return (v & 2 ? 23 - r : r) * 24 + (v & 1 ? 23 - c : c); }).sort((x, y) => x - y); VF[v] = { list: a, set: new Set(a) }; }
  return VF[v];
}
function drawTissue(g, x, y, s, frac, variant, col, wipe) {
  g.save(); g.beginPath(); g.rect(x, y, s, s); g.clip(); g.translate(x, y);
  if (tissue.complete && tissue.naturalWidth) { g.save(); g.translate(s / 2, s / 2); g.scale(variant & 1 ? -1 : 1, variant & 2 ? -1 : 1); g.drawImage(tissue, -s / 2, -s / 2, s, s); g.restore(); }
  if (frac < 0) { g.restore(); return; } // not run yet: just the input
  const ps = s / 24, front = Math.floor(frac * 576), fr = Math.floor(front / 24), fc = front % 24, F = variantFlags(variant);
  if (front < 576) { // veil what has not been scanned yet
    g.fillStyle = 'rgba(250,247,241,.74)';
    g.fillRect(fc * ps, fr * ps, s - fc * ps, ps); g.fillRect(0, (fr + 1) * ps, s, s);
  }
  const paint = (c, from, to) => {
    g.fillStyle = c;
    for (const f of F.list) { if (f >= front) break; const cx = f % 24; if (cx < from || cx >= to) continue; const cy = (f / 24) | 0;
      g.globalAlpha = c === EO ? .68 : .6; g.fillRect(cx * ps, cy * ps, ps + .3, ps + .3);
      g.globalAlpha = 1; // outline only where the neighbour is not flagged, so the region reads as one shape
      const e = Math.max(1.2, s / 130);
      if (!F.set.has(f - 24)) g.fillRect(cx * ps, cy * ps, ps, e);
      if (!F.set.has(f + 24)) g.fillRect(cx * ps, (cy + 1) * ps - e, ps, e);
      if (cx === 0 || !F.set.has(f - 1)) g.fillRect(cx * ps, cy * ps, e, ps);
      if (cx === 23 || !F.set.has(f + 1)) g.fillRect((cx + 1) * ps - e, cy * ps, e, ps);
    }
    g.globalAlpha = 1;
  };
  if (wipe == null) paint(col, 0, 24); else { paint(EO, 0, Math.round(wipe * 24)); paint(HE, Math.round(wipe * 24), 24); }
  if (front > 0 && front < 576) { g.fillStyle = INK; g.fillRect(0, (fr + 1) * ps, s, 1); g.fillRect(fc * ps, fr * ps, ps, ps); }
  g.restore();
}
function drawWard(g, x, y, s, frac, pass, col, wipe) {
  const c = s / 8, bw = c * .82, bh = c * .64;
  g.lineJoin = 'round';
  for (let i = 0; i < 64; i++) {
    const cx = i % 8, bx = x + cx * c + (c - bw) / 2, by = y + ((i / 8) | 0) * c + (c - bh) / 2;
    const k = wipe == null ? col : (cx < wipe * 8 ? EO : HE);
    const seen = pass > 0 || i < frac * 64, fresh = i < frac * 64 && i >= frac * 64 - 10 && frac < 1;
    const alert = seen && ALERTS.includes(i);
    g.beginPath(); g.roundRect(bx, by, bw, bh, bh * .22); g.lineWidth = 1;
    if (alert) { g.fillStyle = k; g.fill(); g.strokeStyle = k; g.beginPath(); g.roundRect(bx - 2.5, by - 2.5, bw + 5, bh + 5, bh * .4); g.stroke(); }
    else if (seen) { g.fillStyle = k; g.globalAlpha = fresh ? .4 : .1; g.fill(); g.globalAlpha = 1; g.strokeStyle = k; g.stroke(); }
    else { g.strokeStyle = 'rgba(23,19,31,.2)'; g.stroke(); }
    const ink = alert ? PAPER : seen ? k : 'rgba(23,19,31,.28)';
    if (WARD) { // this bed's real heart rate over 24 h
      const v = WARD[i], lo = Math.min(...v) - 4, hi = Math.max(...v) + 4, px = bw * .1, py = bh * .2;
      g.beginPath(); v.forEach((h, j) => { const X = bx + px + j / (v.length - 1) * (bw - 2 * px), Y = by + bh - py - (h - lo) / (hi - lo) * (bh - 2 * py); j ? g.lineTo(X, Y) : g.moveTo(X, Y); });
      g.strokeStyle = ink; g.lineWidth = Math.max(.8, s / 210); g.stroke();
    } else { g.fillStyle = ink; g.fillRect(bx + bw * .12, by + bh * .25, bw * .14, bh * .5); }
  }
}
function drawGraph(g, x, y, s, frac, col, wipe) {
  const { nodes, edges, amr } = GRAPH, P = p => [x + p[0] * s, y + p[1] * s], upto = Math.floor(frac * edges.length);
  g.lineCap = 'round';
  edges.forEach((e, i) => {
    const a = P(nodes[e[0]]), b = P(nodes[e[1]]), on = i < upto;
    g.strokeStyle = on ? (wipe == null ? col : ((nodes[e[0]][0] + nodes[e[1]][0]) / 2 < wipe ? EO : HE)) : 'rgba(23,19,31,.16)';
    g.lineWidth = on ? Math.max(1.2, s / 110) : 1; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
  });
  nodes.forEach((n, i) => {
    const p = P(n), on = i < frac * nodes.length, k = wipe == null ? col : (n[0] < wipe ? EO : HE);
    g.fillStyle = on ? k : 'rgba(23,19,31,.3)'; g.beginPath(); g.arc(p[0], p[1], n[2] ? s / 130 * (.4 + .55 * Math.log10(n[2])) : s / 80, 0, 7); g.fill();
    if (on && amr.includes(i)) { g.strokeStyle = k; g.lineWidth = 1.2; g.beginPath(); g.arc(p[0], p[1], s / 22, 0, 7); g.stroke(); g.fillStyle = PAPER; g.beginPath(); g.arc(p[0], p[1], s / 60, 0, 7); g.fill(); }
  });
}
function specimen(g, x, y, s, frac, unit, col, wipe) {
  if (S.wl === 'tumor') drawTissue(g, x, y, s, frac, unit % 4, col, wipe);
  else if (S.wl === 'icu') drawWard(g, x, y, s, frac, unit, col, wipe);
  else drawGraph(g, x, y, s, frac, col, wipe);
}

/* ---------- the run ---------- */
function sim() {
  const wl = WL[S.wl], p = clamp(S.clock / wl.wall), t = p * wl.T;
  return { wl, p, idle: S.clock < 0, sim: t, rt: S.clock - wl.wall, done: Math.min(Math.floor(t / wl.t + 1e-6), wl.n), cur: (t / wl.t) % 1 };
}
function drawStage(s) {
  const g = sg, { wl, p } = s, { W, H, lane, axY, axH, fbY, specX, spec, tapeX, tapeW } = G;
  g.setTransform(DPR, 0, 0, DPR, 0, 0); g.clearRect(0, 0, W, H);
  const live = p > 0 && p < 1, px = tapeX + tapeW * p;

  // specimens
  specimen(g, specX, 0, spec, s.idle ? -1 : p, 0, EO);
  specimen(g, specX, fbY, spec, s.idle ? -1 : s.done >= Math.floor(wl.T / wl.t) && p >= 1 ? 1 : s.cur, p >= 1 ? s.done - 1 : s.done, HE);

  // tracks
  g.fillStyle = 'rgba(23,19,31,.035)'; g.fillRect(tapeX, 0, tapeW, lane); g.fillRect(tapeX, fbY, tapeW, lane);

  // PyTorch: dust up to the playhead
  if (p > 0) g.drawImage(dust, 0, 0, Math.max(1, tapeW * p * DPR), lane * DPR, tapeX, 0, tapeW * p, lane);
  if (live) {
    const r = Math.random; g.fillStyle = EO;
    for (let i = 0; i < 70; i++) { const d = r() * r() * 46; g.globalAlpha = 1 - d / 60; g.fillRect(px - d, Math.floor(r() * lane / 2.5) * 2.5, 1 + r() * 5, 1.5); }
    for (let i = 0; i < 4; i++) S.parts.push({ x: px, y: r() * lane, vx: -(.3 + r() * 1.6), vy: (r() - .5) * 1.6, l: 1 });
    S.parts = S.parts.filter(q => (q.l -= .045) > 0);
    for (const q of S.parts) { q.x += q.vx; q.y += q.vy; if (q.y < 0 || q.y > lane) continue; g.globalAlpha = q.l; g.fillRect(q.x, q.y, 2, 2); }
    g.globalAlpha = 1;
  }

  // FastBio: a few fused blocks per unit, on the same time axis
  const sw = tapeW * wl.t / wl.T, gap = sw > 60 ? 5 : 2, n = Math.ceil(wl.T / wl.t);
  g.save(); g.beginPath(); g.rect(tapeX, fbY, tapeW, lane); g.clip();
  for (let i = 0; i < n; i++) {
    const u0 = i * wl.t; if (s.sim <= u0) break;
    const x0 = tapeX + i * sw; let cum = 0;
    wl.blocks.forEach((f, j) => {
      const bp = clamp((s.sim - (u0 + cum * wl.t)) / (f * wl.t)), bx = x0 + cum * (sw - gap), bwid = f * (sw - gap) - (sw > 60 ? 2 : 1);
      cum += f; if (bp <= 0) return;
      g.fillStyle = HE; g.globalAlpha = 1 - j * (wl.blocks.length > 2 ? .09 : .22); g.fillRect(bx, fbY, bwid * bp, lane);
      if (bp < 1 && live) { g.globalAlpha = 1; g.fillStyle = PAPER; g.fillRect(bx + bwid * bp - 2, fbY, 2, lane); }
    });
    g.globalAlpha = 1;
    const since = (s.sim - (u0 + wl.t)) / wl.T * wl.wall; // wall ms since this unit finished
    if (since >= 0) {
      if (live && since < 260) { g.fillStyle = PAPER; g.globalAlpha = .55 * (1 - since / 260); g.fillRect(x0, fbY, sw - gap, lane); g.globalAlpha = 1; }
      if (sw > 90) { g.fillStyle = PAPER; g.font = `400 ${sw > 200 ? 84 : 62}px "Instrument Serif"`; g.textBaseline = 'alphabetic'; g.fillText(String(i + 1), x0 + 9, fbY + lane - 10); }
    }
  }
  g.restore();

  // axis
  g.font = '500 10.5px "Geist Mono"'; g.textBaseline = 'middle';
  for (let i = 1; i <= n && !s.idle; i++) {
    const tx = tapeX + i * sw; if (tx > tapeX + tapeW + .5) break;
    const major = i % wl.tick === 0, reached = s.sim >= i * wl.t - 1e-6;
    g.fillStyle = reached ? INK : 'rgba(23,19,31,.3)';
    g.fillRect(Math.round(tx - gap / 2) - .5, fbY - (major ? 12 : 4), 1, major ? 12 : 4);
    if (major) { g.textAlign = 'right'; g.fillText(wl.tickLabel(i), tx - gap / 2 - 7, axY + axH - (wl.tick > 1 ? 13 : 9)); }
  }
    g.fillStyle = p >= 1 ? INK : 'rgba(23,19,31,.3)'; g.fillRect(tapeX + tapeW - 1, axY, 1, 12);
  g.textAlign = 'right'; g.fillStyle = p >= 1 ? EO : 'rgba(23,19,31,.4)';
  if (!s.idle) g.fillText(S.wl === 'genome' ? (wl.T > 20 ? fmt(wl.T) + ' s' : 'PyTorch done') : S.wl === 'tumor' ? wl.T.toFixed(1) + ' s' : fmt(wl.T) + ' ms', tapeX + tapeW - 7, axY + 11);
  g.textAlign = 'left'; g.fillStyle = 'rgba(23,19,31,.4)'; g.fillText('0', tapeX + 6, axY + 11);

  // playhead
  if (live) {
    g.fillStyle = INK; g.fillRect(Math.round(px) - .5, 0, 1, H);
    const label = wl.clock(s).join(' '), tw = g.measureText(label).width + 12, lx = clamp(px - tw / 2, tapeX + 14, tapeX + tapeW - tw - 60);
    g.fillRect(lx, axY + 2, tw, 18); g.fillStyle = PAPER; g.textAlign = 'left'; g.fillText(label, lx + 6, axY + 11.5);
  }
}

/* ---------- DOM around the run ---------- */
const el = id => document.getElementById(id);
function setText(node, v) { if (node.textContent !== v) node.textContent = v; }
function buildWorld() {
  const w = el('world'), wl = WL[S.wl];
  const d = wl.d, top = Math.max(d.h0, 24) * 1.06, pc = h => (h / top * 100).toFixed(2) + '%';
  const what = { tumor: `${fmt(d.N)} slides a day`, icu: `${fmt(d.N)} beds, scored every minute`, genome: `${fmt(d.N)} isolates a day` }[S.wl];
  w.innerHTML = `<div class="lab">${what}, GPU time</div>
    <div class="wline" id="wline"><b class="eo">${hrs(d.h0)}</b> becomes <b class="he">${hrs(d.h1)}</b> a day.</div>
    <div class="day"><div class="dl"><span>PyTorch</span><span>FastBio</span></div>
      <div class="dt" style="--m:${pc(24)}"><i class="eo" data-w="${pc(d.h0)}"></i><i class="he" data-w="${pc(d.h1)}"></i><em>one day</em></div></div>
    <div class="money" id="money"><span class="rs">₹</span><span id="rupee"></span> lakh<small>saved a year</small></div>
    <div class="note">${d.label} rented at ₹${d.price}/hr, paid per hour used. ₹${fmt(Math.round(d.day0))} a day becomes ₹${fmt(Math.round(d.day1))}.</div>`;
}
const hrs = h => h < 1 ? Math.round(h * 60) + ' min' : (h < 10 ? h.toFixed(1) : fmt(Math.round(h))) + ' hours';
function updateWorld(rt) {
  const w = rt - 1100, d = WL[S.wl].d;
  el('world').querySelectorAll('.dt i').forEach((n, i) => { n.style.width = `calc(${n.dataset.w} * ${ease(clamp((w - i * 350) / 800)).toFixed(3)})`; });
  el('money').classList.toggle('hide', w < 600 || d.lakh == null);
  setText(el('rupee'), ((d.lakh || 0) * ease(clamp((w - 600) / 1300))).toFixed(1));
}
function drawProof(s) {
  const g = pg; g.setTransform(DPR, 0, 0, DPR, 0, 0); g.clearRect(0, 0, PV, PV);
  if (S.wl !== 'tumor') { g.fillStyle = PAPER; g.fillRect(0, 0, PV, PV); }
  const ready = s.rt >= 0, wipe = S.wipe;
  specimen(g, S.wl === 'tumor' ? 0 : 8, S.wl === 'tumor' ? 0 : 8, S.wl === 'tumor' ? PV : 188, s.idle ? -1 : ready ? 1 : 0, ready ? 1 : 0, EO, ready ? wipe : 0);
  if (ready && wipe > .001 && wipe < .999) { const x = Math.round(wipe * (S.wl === 'tumor' ? 24 : 8)) / (S.wl === 'tumor' ? 24 : 8) * PV; g.fillStyle = INK; g.fillRect(x - .75, 0, 1.5, PV); g.beginPath(); g.arc(x, 102, 5, 0, 7); g.fill(); g.fillStyle = PAPER; g.beginPath(); g.arc(x, 102, 2, 0, 7); g.fill(); }
}
function updateDom(s) {
  const { wl, rt } = s;
  setText(el('pyN'), s.p >= 1 ? '1' : '0'); setText(el('pyU'), wl.unit[s.p >= 1 ? 0 : 1]);
  setText(el('fbN'), String(s.done)); setText(el('fbU'), wl.unit[s.done === 1 ? 0 : 1]);
  const a = wl.py(s), b = wl.fb(s);
  setText(el('pyL1'), a[0]); setText(el('pyL2'), a[1]); setText(el('fbL1'), b[0]); setText(el('fbL2'), b[1]);
  const big = el('big');
  document.body.classList.toggle('idle', s.idle);
  setText(el('axnote'), s.idle ? 'Both start together when you press Run' : wl.axnote(wl));
  const IDLE_LINE = 'The same model on the same GPU, PyTorch and FastBio side by side.';
  if (!s.idle && el('line').textContent === IDLE_LINE) el('line').innerHTML = wl.line(wl);
  if (s.idle) {
    big.className = 'big ready'; setText(el('bigN'), 'Press Run'); setText(el('bigU'), '');
    setText(el('bigLab'), 'Ready'); el('line').classList.remove('hide');
    if (el('line').textContent !== IDLE_LINE) el('line').textContent = IDLE_LINE;
  } else if (rt < 0) {
    const c = wl.clock(s); big.className = 'big clock'; setText(el('bigN'), String(c[0])); setText(el('bigU'), c[1]);
    setText(el('bigLab'), 'Elapsed'); el('line').classList.add('hide');
  } else {
    big.className = 'big' + (wl.x >= 10 ? ' w4' : ''); setText(el('bigU'), '×');
    setText(el('bigN'), (1 + (wl.x - 1) * ease(clamp(rt / 900))).toFixed(1));
    setText(el('bigLab'), 'Same model, same GPU'); el('line').classList.toggle('hide', rt < 700);
  }
  el('checks').querySelectorAll('li').forEach((li, i) => li.classList.toggle('on', rt > 600 + i * 220));
  if (!S.wipeUser) S.wipe = 1 - .5 * ease(clamp((rt - 500) / 900));
  document.querySelector('.pvl .he').classList.toggle('hide', rt < 600);
  document.querySelector('.pvl .eo').classList.toggle('hide', rt < 0);
  updateWorld(rt);
}
function draw() { const s = sim(); drawStage(s); updateDom(s); drawProof(s); }
function loop(now) {
  if (S.running) S.clock = now - S.t0;
  const wl = WL[S.wl];
  draw();
  if (S.clock < wl.wall + 3800) S.raf = requestAnimationFrame(loop);
  else { S.running = false; S.clock = Infinity; draw(); el('run').disabled = false; setText(el('runLabel'), 'Run again'); document.body.classList.remove('running'); }
  if (S.clock >= wl.wall) document.body.classList.remove('running');
}
function run() {
  if (S.running) return;
  cancelAnimationFrame(S.raf);
  pickRun(true); refreshCopy();
  S.running = true; S.t0 = performance.now(); S.clock = 0; S.parts = []; S.wipeUser = false;
  el('run').disabled = true; setText(el('runLabel'), 'Running'); document.body.classList.add('running');
  S.raf = requestAnimationFrame(loop);
}
function reset() {
  cancelAnimationFrame(S.raf); S.running = false; S.clock = -1; S.wipeUser = false; S.parts = [];
  el('run').disabled = false; setText(el('runLabel'), 'Run'); document.body.classList.remove('running');
}

/* ---------- chrome ---------- */
function buildChrome() {
  el('workloads').innerHTML = Object.entries(WL).map(([k, w], i) => `<button data-w="${k}"><b>${w.name}</b><small>${w.sub}</small></button>`).join('');
  el('gpus').innerHTML = Object.entries(GPUS).map(([k, g]) => `<button data-g="${k}"><small>${g.vendor} · ${g.arch}</small>${g.name}${g.live ? '<i class="ld"></i>' : ''}</button>`).join('');
  el('workloads').onclick = e => { const b = e.target.closest('button'); if (b) select(b.dataset.w); };
  el('gpus').onclick = e => { const b = e.target.closest('button'); if (b) { S.gpu = b.dataset.g; select(S.wl); } };
  el('run').onclick = run;
  buildCatalog(); el('btnModels').onclick = () => toggleModels(); el('btnModelsClose').onclick = () => toggleModels(false);
  el('btnCost').onclick = () => toggleCost(); el('btnCostClose').onclick = () => toggleCost(false);
  el('cW').onclick = e => { const b = e.target.closest('button'); if (b) { CC.w = b.dataset.w; buildCost(true); } };
  el('cG').onclick = e => { const b = e.target.closest('button'); if (b) { CC.g = b.dataset.g; buildCost(true); } };
  el('cchips').onclick = e => { const b = e.target.closest('button'); if (b) { BENCH.scale[CC.w] = +b.dataset.n; buildCost(true); } };
  el('cE').onclick = e => { const b = e.target.closest('button'); if (b) { CC.every = +b.dataset.e; buildCost(); } };
  el('cY').onclick = e => { const b = e.target.closest('button'); if (b) { CC.years = +b.dataset.y; buildCost(); } };
  el('cN').oninput = () => { const v = Math.round(+el('cN').value); if (v >= 1 && v <= 1e7) { BENCH.scale[CC.w] = v; buildCost(); } };
  el('cR').oninput = () => { BENCH.scale[CC.w] = fromR(CC.w, +el('cR').value); buildCost(true); };
  el('btnCostReset').onclick = () => { BENCH.scale = { ...SCALE0, ...(BENCH.scale0 || {}) }; CC.years = 1; CC.every = 60; buildCost(true); };
  const mv = e => { if (sim().rt < 600) return; const r = proof.getBoundingClientRect(); S.wipeUser = true; S.wipe = clamp((e.clientX - r.left) / r.width); if (!S.running) draw(); };
  proof.addEventListener('pointermove', mv);
  proof.addEventListener('pointerleave', () => { S.wipeUser = false; if (!S.running) draw(); });
}
function syncChrome() {
  const wl = WL[S.wl], gpu = GPUS[S.gpu];
  document.querySelectorAll('#workloads button').forEach(b => b.classList.toggle('on', b.dataset.w === S.wl));
  document.querySelectorAll('#gpus button').forEach(b => b.classList.toggle('on', b.dataset.g === S.gpu));
  setText(el('target'), gpu.target);
  setText(el('setup'), 'FP16 · baseline PyTorch eager · median of 50 runs');
}
function select(k) {
  S.wl = k; reset();
  const wl = WL[k];
  pickRun(false); refreshCopy();
  el('checks').innerHTML = wl.checks.map(c => `<li><span>${c[0]}</span><b>${c[1]}</b></li>`).join('');
  buildDust(); syncChrome(); draw();
}

/* ---------- live GPU server ---------- */
const T = { connected: false, hist: [], term: null, fit: null, ws: null, auth: 'password' };
function applyState(s) {
  const was = T.connected; T.connected = !!s.connected;
  el('live').classList.toggle('on', T.connected);
  document.querySelector('#gpus [data-g="a4000"]').classList.toggle('live-on', T.connected);
  el('connForm').hidden = T.connected; el('gauges').hidden = !T.connected;
  setText(el('connState'), T.connected ? 'connected to ' + s.target : 'not connected');
  if (!T.connected) { setText(el('liveVals'), 'not connected'); T.hist = []; if (was) closeTerm(); return; }
  if (!was && el('drawer').classList.contains('open')) openTerm();
  const m = s.sample; if (!m) { setText(el('liveVals'), 'waiting for nvidia-smi'); return; }
  const gb = v => (v / 1024).toFixed(1);
  setText(el('liveName'), m.name.replace(/^NVIDIA /, ''));
  setText(el('liveVals'), `${String(Math.round(m.util)).padStart(3)}%  ${gb(m.mem_used)} / ${gb(m.mem_total)} GB  ${Math.round(m.temp)}°C  ${String(Math.round(m.power)).padStart(3)} W`);
  setText(el('gUtil'), String(Math.round(m.util))); el('bUtil').style.width = m.util + '%';
  setText(el('gMem'), gb(m.mem_used)); setText(el('gMemT'), '/ ' + gb(m.mem_total) + ' GB'); el('bMem').style.width = (100 * m.mem_used / m.mem_total) + '%';
  setText(el('gTemp'), String(Math.round(m.temp))); setText(el('gPow'), String(Math.round(m.power)));
  T.hist.push(m.util); if (T.hist.length > 48) T.hist.shift();
  const c = el('spark'), g = c.getContext('2d'); g.clearRect(0, 0, 144, 36); g.fillStyle = HE;
  T.hist.forEach((u, i) => { const h = Math.max(2, u / 100 * 34); g.fillRect((48 - T.hist.length + i) * 3, 36 - h, 2, h); });
  const d = document.querySelector('.live .dot'); d.classList.add('tick'); setTimeout(() => d.classList.remove('tick'), 300);
}
function telemetry() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/telemetry`);
  ws.onmessage = e => applyState(JSON.parse(e.data));
  ws.onclose = () => { applyState({ connected: false }); setTimeout(telemetry, 1500); };
}
function openTerm() {
  if (T.term || !T.connected) return;
  el('termHint').hidden = true;
  const term = T.term = new Terminal({
    fontFamily: '"Geist Mono", ui-monospace, monospace', fontSize: 12.5, lineHeight: 1.25, cursorBlink: true, allowTransparency: true,
    theme: { background: '#00000000', foreground: INK, cursor: HE, cursorAccent: PAPER, selectionBackground: 'rgba(63,43,150,.22)',
      black: INK, red: '#C2255C', green: '#2B7A4B', yellow: '#9A6700', blue: HE, magenta: EO, cyan: '#0E7490', white: '#6B6675',
      brightBlack: '#8A8593', brightRed: EO, brightGreen: '#2B7A4B', brightYellow: '#9A6700', brightBlue: '#5B45C9', brightMagenta: EO, brightCyan: '#0E7490', brightWhite: INK },
  });
  const fit = T.fit = new FitAddon.FitAddon(); term.loadAddon(fit); term.open(el('term')); fit.fit();
  const ws = T.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/terminal`);
  const send = o => ws.readyState === 1 && ws.send(JSON.stringify(o));
  ws.onopen = () => { send({ type: 'resize', cols: term.cols, rows: term.rows }); term.focus(); };
  ws.onmessage = e => term.write(e.data);
  term.onData(d => send({ type: 'input', data: d }));
  term.onResize(({ cols, rows }) => send({ type: 'resize', cols, rows }));
}
function closeTerm() { if (T.ws) T.ws.close(); if (T.term) T.term.dispose(); T.term = T.ws = T.fit = null; el('termHint').hidden = false; }
function toggleDrawer(open) {
  const d = el('drawer'); open = open ?? !d.classList.contains('open'); d.classList.toggle('open', open);
  if (open) setTimeout(() => { if (T.connected) { openTerm(); T.fit && T.fit.fit(); T.term && T.term.focus(); } else el('fPass').focus(); }, 240);
  else document.activeElement && document.activeElement.blur();
}
function wireServer() {
  el('btnTerm').onclick = () => { toggleModels(false); toggleCost(false); toggleDrawer(); }; el('live').onclick = () => toggleDrawer(true); el('btnClose').onclick = () => toggleDrawer(false);
  el('authSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; T.auth = b.dataset.a;
    el('authSeg').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    el('lPass').hidden = T.auth !== 'password'; el('lKey').hidden = el('lPhrase').hidden = T.auth !== 'key'; };
  el('connForm').onsubmit = async e => {
    e.preventDefault(); const btn = el('btnConn'); btn.disabled = true; btn.textContent = 'Connecting'; setText(el('connErr'), '');
    const body = { host: el('fHost').value, user: el('fUser').value, port: +el('fPort').value || 22 };
    if (T.auth === 'password') body.password = el('fPass').value; else { body.key_path = el('fKey').value || '~/.ssh/id_ed25519'; body.passphrase = el('fPhrase').value || null; }
    try { const r = await fetch('/api/connect', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); const j = await r.json();
      if (!j.ok) setText(el('connErr'), j.error || 'Could not connect'); else { el('fPass').value = ''; applyState(j); if (S.gpu !== 'a4000') { S.gpu = 'a4000'; select(S.wl); } openTerm(); }
    } catch (err) { setText(el('connErr'), String(err)); }
    btn.disabled = false; btn.textContent = 'Connect';
  };
  el('btnDisc').onclick = () => fetch('/api/disconnect', { method: 'POST' }).then(r => r.json()).then(applyState);
  window.addEventListener('resize', () => { T.fit && T.fit.fit(); });
  fetch('/api/state').then(r => r.json()).then(s => { el('fHost').value = s.defaults.host; el('fUser').value = s.defaults.user; el('fPort').value = s.defaults.port; applyState(s); }).catch(() => {});
  telemetry();
}

/* ---------- boot ---------- */
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const typing = e.target.closest && e.target.closest('input, textarea, .xterm');
  if (e.key === 'Escape' && !e.target.closest('.xterm')) { toggleModels(false); toggleCost(false); return toggleDrawer(false); }
  if (typing) return;
  const k = e.key.toLowerCase();
  if (k === 'h') return;
  if (k === 'm') return toggleModels();
  if (k === 'c') return toggleCost();
  if (document.querySelector('.sheet.open')) return;
  if (k === 'r') run(); else if (k === 't') { e.preventDefault(); toggleDrawer(); }
  else if ('123'.includes(k) && k) select(Object.keys(WL)[+k - 1]);
});
window.addEventListener('resize', () => { layout(); dustKey = ''; buildDust(); draw(); });
async function boot() {
  buildChrome();
  await fetch('benchmarks.json').then(r => r.json()).then(j => { if (j && j.gpus && j.gpus.a4000) { BENCH = j; BENCH.scale0 = { ...(j.scale || {}) }; } }).catch(() => {});
  const [, , flags] = await Promise.all([
    fetch('assets/ward.json').then(r => r.json()).then(w => { if (w.beds && w.beds.length >= 64) { WARD = w.beds; ALERTS = w.alerts; } }).catch(() => {}),
    fetch('assets/graph.json').then(r => r.json()).then(j => { if (j.nodes && j.edges) GRAPH = { nodes: j.nodes, edges: j.edges, amr: [] }; }).catch(() => {}),
    fetch('assets/tissue_004.flags.json').then(r => r.json()).catch(() => ({ flagged: [] })),
    new Promise(res => { tissue.onload = tissue.onerror = res; tissue.src = 'assets/tissue_004.png'; }),
    document.fonts.load('400 60px "Instrument Serif"'), document.fonts.load('500 11px "Geist Mono"'), document.fonts.ready,
  ]);
  FLAGS = (Array.isArray(flags) ? flags : flags.flagged || flags.flags || flags.indices || []).map(Number).sort((a, b) => a - b);
  layout(); select('tumor'); wireServer();
  // test hooks: freeze the run at a given wall-clock ms
  window.fastbio = { run, select, api: { drawTissue, rng, kernels: KERNELS, toggleModels, toggleCost, toggleDrawer, gpu: () => GPUS[S.gpu], tumor: () => medianRun(runsFor(S.gpu, 'tumor').runs) }, seek(ms) { cancelAnimationFrame(S.raf); S.running = false; S.clock = ms; S.parts = []; draw(); } };
}
boot();
})();
