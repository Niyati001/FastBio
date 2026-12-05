// Records the "How it works" walkthrough, then one live run, to media/. Needs the app running on :8000 and ffmpeg.
// node tools/record_video.js [outDir]
const { chromium } = require('playwright');
(async () => {
  const dir = process.argv[2] || 'media';
  const b = await chromium.launch();
  const c = await b.newContext({ viewport: { width: 1440, height: 900 }, recordVideo: { dir, size: { width: 1440, height: 900 } } });
  const p = await c.newPage(); await p.goto('http://localhost:8000/'); await p.waitForTimeout(1500);
  await p.click('[data-g="a4000"]'); await p.keyboard.press('h'); await p.waitForTimeout(33500);
  await p.keyboard.press('h'); await p.waitForTimeout(1800);
  await p.keyboard.press('r'); await p.waitForTimeout(11000);
  const v = p.video(); await c.close(); console.log(await v.path()); await b.close();
})();
