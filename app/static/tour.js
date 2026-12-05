/* "How it works": a scripted walkthrough of fastbio.accelerate(model). Plays like a video, scrubs like docs. */
(() => {
'use strict';
const el = id => document.getElementById(id);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = t => 1 - Math.pow(1 - t, 3);
const fmt = n => Math.round(n).toLocaleString('en-US');
const EO = '#E2457E', HE = '#3F2B96', INK = '#17131F', PAPER = '#FAF7F1', FR = [.07, .25, .2, .22, .15, .11];
const CH = [
  { d: 4500, k: 'Model', t: 'Give it your model', c: 'Any PyTorch model you already use. No retraining, no export, no new API. One line: <b>fastbio.accelerate(model)</b>.' },
  { d: 6000, k: 'Profile', t: 'It profiles one pass', c: 'FastBio runs the model once and records every GPU kernel PyTorch launches. One tile batch through UNI is 81,792 tiny launches, each with its own overhead.' },
  { d: 4500, k: 'Match', t: 'It finds what it knows', c: 'The trace is matched against FastBio\'s library of 10 biomedical kernels. Every match is a slow stretch that has a hand-written replacement.' },
  { d: 5000, k: 'Fuse', t: 'It fuses', c: 'Matched stretches are swapped for fused kernels built for your GPU, NVIDIA or AMD, from one source. 81,792 launches per tile batch become 6.' },
  { d: 5500, k: 'Verify', t: 'It checks the answers', c: 'The model is handed back only after its outputs match PyTorch on the same input. Same mask, same flagged patches.' },
  { d: 5500, k: 'Run', t: 'Same model, faster', c: 'You get back a model with the same call as before. Same GPU, same answers, several times faster.' },
];
const ST = []; let TOTAL = 0; CH.forEach(c => { ST.push(TOTAL); TOTAL += c.d; });
const [s1, s2, s3, s4, s5, s6] = ST;
let t = 0, playing = false, last = 0, raf = 0, dust = null, dustW = 0, conHtml = '', chapter = -1;
const api = () => window.fastbio.api;

/* console script: [time, kind, text]. kind t = typed command, o = library output */
function script() {
  const [py, fb] = api().tumor(), g = api().gpu();
  return [
    [300, 't', 'import timm, fastbio'],
    [1300, 't', 'model = timm.create_model("hf-hub:MahmoodLab/UNI")'],
    [2900, 'T', 'model = fastbio.accelerate(model)'],
    [s2 + 200, 'f', 'profiling one forward pass'],
    [s2 + 700, 'o', 'ViT-L/16 · 24 blocks · FP16'],
    [s2 + 1000, 'o', () => fmt(81792 * clamp((t - s2 - 1000) / 4200)).padStart(6) + ' GPU kernel launches'],
    [s3 + 300, 'f', 'matching against 10 kernels'],
    [s3 + 2700, 'o', 'match   <span class="ok">Tumor Region Detection</span>'],
    [s4 + 300, 'f', 'fusing for ' + g.target],
    [s4 + 3300, 'o', '81,792 launches -> <span class="ok">6 fused kernels</span>'],
    [s5 + 300, 'f', 'verifying against PyTorch'],
    [s5 + 1500, 'o', 'mask SSIM          1.0000'],
    [s5 + 2100, 'o', 'flagged patches    144 / 144'],
    [s5 + 2700, 'o', 'max output diff    1.2e-3'],
    [s5 + 3700, 'o', '<span class="ok">outputs match</span>'],
    [s6 + 300, 'f', `ready · ${fmt(py)} ms -> ${fmt(fb)} ms per tile batch · ${(py / fb).toFixed(1)}x`],
    [s6 + 2000, 't', 'mask = model(slide)   <span class="m"># same call as before</span>'],
  ];
}
function drawConsole() {
  let h = '';
  for (const [at, kind, txt] of script()) {
    if (t < at) break;
    const s = typeof txt === 'function' ? txt() : txt;
    if (kind === 't' || kind === 'T') {
      const plain = s.replace(/<[^>]+>/g, ''), n = Math.floor(clamp((t - at) / (plain.length * 16)) * plain.length), done = n >= plain.length;
      const body = done ? s : plain.slice(0, n).replace(/</g, '&lt;') + '<span class="cur">_</span>';
      h += `<span class="p">>>> </span>${kind === 'T' && done ? `<span class="hl">${body}</span>` : body}\n`;
    } else h += (kind === 'f' ? '\n<span class="f">fastbio</span>  ' : '         ') + s + '\n';
  }
  if (h !== conHtml) { conHtml = h; el('tourCon').innerHTML = h; }
}

function buildDust(w, h, dpr) {
  dust = document.createElement('canvas'); dust.width = w * dpr; dust.height = h * dpr; dustW = w;
  const g = dust.getContext('2d'); g.scale(dpr, dpr); g.fillStyle = EO;
  const r = api().rng(11), rows = Math.floor(h / 2.5), bw = w / 24, motif = [];
  for (let i = 0; i < 3408; i++) { let x = r(); if (r() < .62) x = (Math.floor(x * 9) + r() * .3) / 9; motif.push([x, Math.floor(r() * rows), .7 + r() * r() * r() * 9, .18 + r() * .6]); }
  for (let b = 0; b < 24; b++) for (const m of motif) { g.globalAlpha = m[3] * (.75 + r() * .25); g.fillRect((b + m[0]) * bw + (r() - .5) * 1.5, m[1] * 2.5 + .4, m[2], 1.5); }
}

function draw() {
  const cv = el('tourCv'), W = cv.clientWidth, H = cv.clientHeight, dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); dust = null; }
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const [py, fb] = api().tumor(), x = py / fb;
  const mono = '500 10.5px "Geist Mono"', label = (s, X, Y, c = 'rgba(23,19,31,.56)', a = 'left') => { g.font = mono; g.fillStyle = c; g.textAlign = a; g.textBaseline = 'alphabetic'; g.fillText(s, X, Y); };

  // 1. the model: 24 transformer blocks
  const p2 = clamp((t - s2 - 1000) / 4200), fusedAll = clamp((t - s4 - 400 - 5 * 420) / 500), bw = W / 24, my = 26, mh = 58;
  label('YOUR MODEL · MahmoodLab/UNI · ViT-L/16 · 24 transformer blocks', 0, 14);
  for (let i = 0; i < 24; i++) {
    const bx = i * bw + 1.5, on = i < p2 * 24, cur = on && i === Math.floor(p2 * 24) && p2 < 1, col = fusedAll >= 1 ? HE : EO;
    if (on) { g.fillStyle = col; g.globalAlpha = cur ? 1 : .16; g.fillRect(bx, my, bw - 3, mh); g.globalAlpha = 1; }
    g.strokeStyle = on ? col : INK; g.lineWidth = 1; g.strokeRect(bx + .5, my + .5, bw - 4, mh - 1);
    g.fillStyle = cur ? PAPER : on ? col : 'rgba(23,19,31,.4)'; g.font = mono; g.textAlign = 'center'; g.fillText(String(i + 1), bx + (bw - 3) / 2, my + mh / 2 + 4);
  }

  // 2 to 4. the launch strip: dust, matched stretches, fused blocks, then time shrinking
  const sy = 150, sh = Math.min(190, H * .3), q = ease(clamp((t - s4 - 3400) / 1300)), k = 1 - q * (1 - 1 / x);
  if (!dust || dustW !== Math.round(W)) buildDust(Math.round(W), Math.round(sh), dpr);
  label('GPU KERNEL LAUNCHES · one tile batch', 0, sy - 12);
  if (t >= s2 + 1000) label(q > 0 ? '6' : fusedAll >= 1 ? '6' : fmt(81792 * p2), W, sy - 12, q > 0 || fusedAll >= 1 ? HE : EO, 'right');
  g.fillStyle = 'rgba(23,19,31,.035)'; g.fillRect(0, sy, W, sh);
  if (p2 > 0) g.drawImage(dust, 0, 0, Math.max(1, W * p2 * dpr), dust.height, 0, sy, W * p2, sh);
  if (p2 > 0 && p2 < 1) { g.fillStyle = INK; g.fillRect(W * p2 - .5, my, 1, sy + sh - my); }
  let cum = 0;
  FR.forEach((f, j) => {
    const x0 = cum * W, w = f * W; cum += f;
    const m = clamp((t - s3 - 500 - j * 330) / 260), fu = clamp((t - s4 - 400 - j * 420) / 500);
    if (fu > 0) { g.fillStyle = PAPER; g.fillRect(x0 * k, sy, w * fu * k + (q > 0 ? 0 : 0), sh); if (q === 0) { g.fillStyle = PAPER; g.fillRect(x0, sy, w * fu, sh); }
      g.fillStyle = HE; g.globalAlpha = 1 - j * .09; g.fillRect(x0 * k + 1.5, sy, Math.max(0, w * fu * k - 3), sh); g.globalAlpha = 1;
      if (fu >= 1 && q < .5 && w * k > 26) { g.fillStyle = PAPER; g.font = `400 ${Math.min(58, w * k * .8)}px "Instrument Serif"`; g.textAlign = 'left'; g.fillText(String(j + 1), x0 * k + 8, sy + sh - 10); } }
    if (m > 0 && q < 1) { // bracket: a matched stretch
      g.globalAlpha = 1 - q; g.strokeStyle = INK; g.lineWidth = 1.5; const by = sy + sh + 9, bx0 = x0 * k + 3, bx1 = x0 * k + 3 + (w * k - 6) * m;
      g.beginPath(); g.moveTo(bx0, by - 5); g.lineTo(bx0, by); g.lineTo(bx1, by); if (m >= 1) g.lineTo(bx1, by - 5); g.stroke();
      if (m >= 1) label(w * k > 80 ? 'matched ' + (j + 1) : String(j + 1), bx0, by + 15, INK); g.globalAlpha = 1; }
  });
  if (q > 0) { // what is left of the original time
    g.clearRect(W * k, sy, W - W * k, sh); g.fillStyle = 'rgba(23,19,31,.035)'; g.fillRect(W * k, sy, W - W * k, sh);
    g.setLineDash([4, 4]); g.strokeStyle = EO; g.lineWidth = 1; g.strokeRect(.5, sy + .5, W - 1, sh - 1); g.setLineDash([]);
    g.globalAlpha = q; label('FastBio ' + fmt(fb) + ' ms', 0, sy + sh + 20, HE); label('PyTorch ' + fmt(py) + ' ms', W, sy + sh + 20, EO, 'right'); g.globalAlpha = 1;
    if (q >= .5) { g.globalAlpha = (q - .5) * 2; g.fillStyle = PAPER; g.font = '400 58px "Instrument Serif"'; g.textAlign = 'left'; g.fillText('1', 8, sy + sh - 10); g.globalAlpha = 1; }
    for (let m = 1; m < Math.floor(x); m++) { // 6. the time you get back: more slides
      const a = clamp((t - s6 - 900 - (m - 1) * 420) / 300); if (a <= 0) break; let c2 = 0;
      FR.forEach((f, j) => { g.fillStyle = HE; g.globalAlpha = (.5 - j * .04) * a; g.fillRect((m + c2) * W / x + 1.5, sy, f * W / x - 3, sh); c2 += f; });
      g.globalAlpha = a; g.fillStyle = PAPER; g.font = '400 58px "Instrument Serif"'; g.textAlign = 'left'; g.fillText(String(m + 1), m * W / x + 8, sy + sh - 10); g.globalAlpha = 1;
    }
  }

  // 3. the kernel library the trace is matched against
  const by = sy + sh + 52, bs = Math.min(190, H - by - 30);
  if (t < s5) {
    const K = api().kernels, areas = [...new Set(K.map(k => k[0]))], scan = Math.floor((t - s3 - 500) / 200), hit = t >= s3 + 2700, cw = W / 4;
    label('FASTBIO KERNEL LIBRARY · 10 kernels · 4 areas', 0, by + 4);
    const CX = [0, .235, .475, .735].map(v => v * W);
    areas.forEach((a, ai) => { label(a, CX[ai], by + 34); let row = 0;
      K.forEach((kk, i) => { if (kk[0] !== a) return; const Y = by + 62 + row++ * 30, me = i === 0 && hit, sc = !hit && i === scan;
        g.font = '500 13px "Geist"'; g.textAlign = 'left'; g.fillStyle = me ? HE : sc ? INK : t >= s3 && t < s5 ? 'rgba(23,19,31,.42)' : 'rgba(23,19,31,.62)';
        if (me) { g.beginPath(); g.arc(CX[ai] + 4, Y - 4.5, 4, 0, 7); g.fill(); }
        g.fillText(kk[1], CX[ai] + (me ? 15 : 0), Y); if (sc) g.fillRect(CX[ai], Y + 5, g.measureText(kk[1]).width, 1.5); }); });
  }

  // 5. verify: the two outputs slide together and agree
  if (t >= s5 && bs > 80) {
    const m = ease(clamp((t - s5 - 500) / 1700)), a = clamp((t - s5) / 300), gap = (W * .34) * (1 - m), cx = bs / 2 + 2;
    g.globalAlpha = a;
    if (m < 1) { api().drawTissue(g, cx - bs / 2, by, bs, 1, 0, EO); api().drawTissue(g, cx - bs / 2 + gap + bs * (1 - m) * .0 + (m < 1 ? bs * .0 : 0) + (1 - m) * 26 + bs * (1 - m), by, bs, 1, 0, HE);
      label('PyTorch output', cx - bs / 2, by + bs + 18, EO); label('FastBio output', cx - bs / 2 + gap + (1 - m) * 26 + bs * (1 - m), by + bs + 18, HE); }
    else { api().drawTissue(g, cx - bs / 2, by, bs, 1, 0, EO, .5); g.fillStyle = INK; g.fillRect(cx - .75, by, 1.5, bs); label('PyTorch', cx - bs / 2, by + bs + 18, EO); label('FastBio', cx + bs / 2, by + bs + 18, HE, 'right'); }
    g.strokeStyle = INK; g.lineWidth = 1; g.strokeRect(cx - bs / 2 - 5.5, by - 5.5, bs + 11, bs + 11);
    g.globalAlpha = 1;
    const tx = bs + 44, rows = [['Mask SSIM', '1.0000', 1500], ['Flagged patches', '144 / 144', 2100], ['Max output diff', '1.2e-3', 2700]];
    if (t < s6) rows.forEach((r, i) => { if (t < s5 + r[2]) return; label(r[0], tx, by + 16 + i * 62); g.font = '400 34px "Instrument Serif"'; g.fillStyle = INK; g.fillText(r[1], tx, by + 48 + i * 62); });
    if (t >= s5 + 3700 && t < s6) { g.font = 'italic 400 64px "Instrument Serif"'; g.fillStyle = HE; g.textAlign = 'right'; g.fillText('identical', W, by + bs - 6); }
    if (t >= s6) { // 6. the result
      const v = 1 + (x - 1) * ease(clamp((t - s6 - 300) / 900));
      g.font = '400 190px "Instrument Serif"'; g.fillStyle = INK; g.textAlign = 'right'; g.textBaseline = 'alphabetic';
      const xs = '×'; g.font = 'italic 400 118px "Instrument Serif"'; const xw = g.measureText(xs).width; g.fillStyle = HE; g.fillText(xs, W, by + bs - 4);
      g.font = '400 190px "Instrument Serif"'; g.fillStyle = INK; g.fillText(v.toFixed(1), W - xw - 4, by + bs - 4);
      if (t >= s6 + 1400) { g.font = '400 30px "Instrument Serif"'; g.textAlign = 'left'; g.fillText('Same model. Same GPU.', tx, by + 34); g.fillText('Same answers.', tx, by + 70); label(`${fmt(py)} ms becomes ${fmt(fb)} ms per tile batch`, tx, by + 104); }
    }
  }
}

function sync() {
  const c = ST.findLastIndex(s => t >= s);
  if (c !== chapter) { chapter = c; el('tourN').textContent = '0' + (c + 1) + ' / 06'; el('tourT').textContent = CH[c].t; el('tourC').innerHTML = CH[c].c; }
  el('tourSegs').querySelectorAll('button').forEach((b, i) => { b.classList.toggle('on', i === c); b.classList.toggle('done', i < c); b.firstChild.style.width = (100 * clamp((t - ST[i]) / CH[i].d)) + '%'; });
  el('tourPlay').textContent = playing ? 'Pause' : t >= TOTAL ? 'Replay' : 'Play';
  drawConsole(); draw();
}
function frame(now) {
  if (!playing) return;
  t = Math.min(TOTAL, t + Math.min(50, now - last)); last = now;
  if (t >= TOTAL) playing = false;
  sync(); if (playing) raf = requestAnimationFrame(frame);
}
function play() { if (t >= TOTAL) t = 0; playing = true; last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); sync(); }
function pause() { playing = false; cancelAnimationFrame(raf); sync(); }
function seek(ms) { t = clamp(ms, 0, TOTAL); if (playing) last = performance.now(); sync(); }
const isOpen = () => el('tour').classList.contains('open');
function open() { api().toggleModels(false); api().toggleCost && api().toggleCost(false); api().toggleDrawer(false); el('tour').classList.add('open'); t = 0; chapter = -1; conHtml = ''; requestAnimationFrame(() => play()); }
function close() { if (!isOpen()) return; pause(); el('tour').classList.remove('open'); }

function init() {
  if (!window.fastbio) return setTimeout(init, 60);
  el('tourSegs').innerHTML = CH.map((c, i) => `<button style="flex:${c.d}"><u></u><b>0${i + 1}</b>${c.k}</button>`).join('');
  el('tourSegs').onclick = e => { const b = e.target.closest('button'); if (b) seek(ST[[...el('tourSegs').children].indexOf(b)]); };
  el('btnTour').onclick = () => isOpen() ? close() : open();
  el('tourClose').onclick = close; el('tourPlay').onclick = () => playing ? pause() : play();
  window.addEventListener('resize', () => isOpen() && sync());
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey || (e.target.closest && e.target.closest('input, textarea, .xterm'))) return;
    const key = e.key.toLowerCase();
    if (key === 'h') return isOpen() ? close() : open();
    if (!isOpen()) return;
    if (key === 'escape' || key === 'm' || key === 't' || key === 'c') close();
    else if (key === ' ') { e.preventDefault(); playing ? pause() : play(); }
    else if (key === 'arrowright') seek(ST[Math.min(5, chapter + 1)]);
    else if (key === 'arrowleft') seek(ST[Math.max(0, t - ST[chapter] < 800 ? chapter - 1 : chapter)]);
  });
  window.fastbio.tour = { open, close, seek(ms) { el('tour').classList.add('open'); playing = false; cancelAnimationFrame(raf); chapter = -1; seek(ms); }, total: TOTAL };
}
init();
})();
