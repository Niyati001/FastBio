// End-to-end check against the local fake sshd: real run, live telemetry, terminal. node tools/e2e.js
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('console', m => m.type() === 'error' && errs.push(m.text()));
  await p.goto('http://localhost:8000/'); await p.waitForTimeout(800);
  // real run, measure frame pacing
  await p.evaluate(() => { window.__f = []; let l = performance.now(); (function t(n) { window.__f.push(n - l); l = n; requestAnimationFrame(t); })(l); });
  await p.keyboard.press('r'); await p.waitForTimeout(2400);
  await p.screenshot({ path: 'screenshots/08-live-run.png' });
  await p.waitForTimeout(2600); await p.screenshot({ path: 'screenshots/09-live-reveal.png' });
  await p.waitForTimeout(4200);
  const f = await p.evaluate(() => window.__f.slice(5)); f.sort((a, b) => a - b);
  console.log('frames', f.length, 'median ms', f[f.length >> 1].toFixed(1), 'p95 ms', f[Math.floor(f.length * .95)].toFixed(1));
  console.log('after run:', await p.textContent('#runLabel'), '|', await p.textContent('#bigN'), '|', await p.textContent('#wline'), '|', await p.textContent('#money'));
  // connect to the fake server
  await p.keyboard.press('t'); await p.waitForTimeout(400);
  await p.fill('#fHost', '127.0.0.1'); await p.fill('#fPort', '2222'); await p.fill('#fPass', 'nope'); await p.click('#btnConn'); await p.waitForTimeout(1200);
  console.log('bad password ->', await p.textContent('#connErr'));
  await p.fill('#fPass', 'demo'); await p.click('#btnConn'); await p.waitForTimeout(3500);
  await p.keyboard.type('nvidia-smi && echo terminal-ok-$((40+2))\n'); await p.waitForTimeout(1500);
  console.log('live:', (await p.textContent('#liveVals')).trim(), '|', await p.textContent('#connState'));
  console.log('terminal ok:', (await p.textContent('.xterm-rows')).includes('terminal-ok-42'));
  await p.screenshot({ path: 'screenshots/10-server-terminal.png' });
  await p.click('#btnClose'); await p.waitForTimeout(500); await p.screenshot({ path: 'screenshots/11-live-header.png' });
  console.log('errors:', errs.length ? errs : 'none'); await b.close();
})();
