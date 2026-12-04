// 用法：
//   node render.js stills 3 7.5 10.5          渲染指定秒数的单帧到 out/still-*.png（不含实拍素材）
//   node render.js video                      逐帧渲染 1080p → 合成跑车素材 → out/video.mp4 + 分段
//   node render.js video --reuse-frames       复用已渲染的帧，只重新合成（换素材时用）
//
// 实拍素材：把跑车堵车的视频放到 assets/highway.mp4（取开头 3 秒，铺满画中画区域）。
// 没有素材时用灰色占位画面，方便先看节奏。
const { chromium } = require('playwright');
const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const FPS = 30;
const [mode, ...args] = process.argv.slice(2);
const out = path.join(__dirname, 'out');
const ff = (...a) => execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...a], { stdio: 'inherit' });

// 分段：方便剪辑按节拍调整
const SEGMENTS = [
  ['01-day-peak', 0, 4.5], ['02-night-floor', 4.5, 8.5], ['03-gauge', 8.5, 12], ['04-supercar-pip', 12, 15],
  ['05-on-off-cycle', 15, 19.5], ['06-1to5-800kwh', 19.5, 24], ['07-87pct', 24, 29], ['08-fault-split', 29, 35], ['09-ending', 35, 40],
];

(async () => {
  fs.mkdirSync(out, { recursive: true });
  const reuse = args.includes('--reuse-frames');
  const dir = path.join(out, 'frames');
  let PIP, DURATION;

  if (!(mode === 'video' && reuse)) {
    const browser = await chromium.launch();
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
    page.on('pageerror', e => { console.error('page error:', e.message); process.exit(1); });
    await page.goto('file://' + path.join(__dirname, 'index.html'));
    await page.evaluate(() => window.ready);
    ({ PIP, DURATION } = await page.evaluate(() => ({ PIP: window.PIP, DURATION: window.DURATION })));

    if (mode === 'stills') {
      for (const t of args) {
        await page.evaluate(t => window.renderAt(t), +t);
        await page.screenshot({ path: path.join(out, `still-${t}s.png`) });
      }
      await browser.close();
      return;
    }
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir, { recursive: true });
    const total = Math.round(DURATION * FPS);
    for (let f = 0; f < total; f++) {
      await page.evaluate(t => window.renderAt(t), f / FPS);
      // omitBackground：画中画区域是透明的，后面把素材垫在下面
      await page.screenshot({ path: path.join(dir, `${String(f).padStart(4, '0')}.png`), omitBackground: true });
      if (f % 150 === 0) console.log(`frame ${f}/${total}`);
    }
    fs.writeFileSync(path.join(out, 'cues.json'), JSON.stringify(await page.evaluate(() => window.CUES), null, 1));
    fs.writeFileSync(path.join(out, 'meta.json'), JSON.stringify({ PIP, DURATION }));
    await browser.close();
  } else {
    ({ PIP, DURATION } = JSON.parse(fs.readFileSync(path.join(out, 'meta.json'), 'utf8')));
  }

  // ── 合成：黑底 + 画中画素材（12–15s）+ 逐帧动画（带透明洞） ──
  const footage = path.join(__dirname, 'assets', 'highway.mp4');
  const pipDur = PIP.t1 - PIP.t0;
  const src = fs.existsSync(footage)
    ? ['-i', footage]
    : ['-f', 'lavfi', '-i', `color=c=0x2a323b:s=${PIP.w}x${PIP.h}:r=${FPS}:d=${pipDur},drawgrid=w=64:h=64:t=2:c=0x3a444f`];
  if (!fs.existsSync(footage)) console.log('assets/highway.mp4 不存在，画中画先用占位画面');
  const video = path.join(out, 'video.mp4');
  ff('-f', 'lavfi', '-i', `color=c=black:s=1920x1080:r=${FPS}:d=${DURATION}`,
     ...src,
     '-framerate', String(FPS), '-i', path.join(dir, '%04d.png'),
     '-filter_complex',
     `[1:v]trim=duration=${pipDur},setpts=PTS-STARTPTS,fps=${FPS},scale=${PIP.w}:${PIP.h}:force_original_aspect_ratio=increase,crop=${PIP.w}:${PIP.h},setsar=1,setpts=PTS+${PIP.t0}/TB[pip];` +
     `[0:v][pip]overlay=${PIP.x}:${PIP.y}:eof_action=pass:enable='between(t,${PIP.t0},${PIP.t1})'[base];` +
     `[base][2:v]overlay=0:0:format=auto,format=yuv420p[v]`,
     '-map', '[v]', '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-profile:v', 'high', '-pix_fmt', 'yuv420p',
     '-r', String(FPS), '-t', String(DURATION), '-movflags', '+faststart', video);
  console.log('wrote', video);

  // ── 分段 ──
  const segDir = path.join(out, 'segments');
  fs.rmSync(segDir, { recursive: true, force: true }); fs.mkdirSync(segDir, { recursive: true });
  for (const [name, a, b] of SEGMENTS) {
    ff('-ss', String(a), '-i', video, '-t', String(b - a), '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', path.join(segDir, `${name}.mp4`));
  }
  console.log('wrote segments');

  // ── 可选音效轨（单独交付，不混进成片）+ 一条带音效的预览 ──
  const wav = path.join(out, 'sfx.wav');
  execFileSync('python3', ['-I', path.join(__dirname, 'sfx.py'), path.join(out, 'cues.json'), wav, String(DURATION)], { stdio: 'inherit' });
  ff('-i', video, '-i', wav, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', path.join(out, 'preview-with-sfx.mp4'));
  console.log('wrote sfx.wav + preview-with-sfx.mp4');
})();
