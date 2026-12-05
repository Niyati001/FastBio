// usage: node tools/shot.js <url> <out.png> [waitMs] [jsToEval]
const { chromium } = require('playwright');
(async () => { const [url, out, wait = '600', js] = process.argv.slice(2);
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  p.on('pageerror', e => console.log('PAGEERROR', e.message)); p.on('console', m => m.type() === 'error' && console.log('CONSOLE', m.text()));
  await p.goto(url); if (js) await p.evaluate(js); await p.waitForTimeout(+wait); await p.screenshot({ path: out }); await b.close(); })();
