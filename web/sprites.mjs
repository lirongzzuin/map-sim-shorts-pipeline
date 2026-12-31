// 글자 조각 그림: 설치된 Chrome 으로 투명 배경 위에 글자를 한 장에 모두 그리고 자리(rect)를 알려 준다.
//   node sprites.mjs <items.json> <out.png>      items: [{html, cls}]  → stdout 에 [[x,y,w,h],...]
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const [src, out] = process.argv.slice(2), here = pathToFileURL(dirname(fileURLToPath(import.meta.url)) + '/').href;
const items = JSON.parse(readFileSync(src, 'utf8')), dir = mkdtempSync(join(tmpdir(), 'mapsim-')), page = join(dir, 'p.html');
writeFileSync(page, `<!doctype html><meta charset=utf-8><link rel=stylesheet href="${here}style.css"><body>${items.map(i => `<div class="s ${i.cls}">${i.html}</div>`).join('')}`);
const chrome = spawn(process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${dir}/u`, '--allow-file-access-from-files', '--hide-scrollbars', '--no-first-run', '--disable-extensions', '--disable-background-networking', '--force-color-profile=srgb', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const clean = () => { try { chrome.kill('SIGKILL'); } catch { } try { rmSync(dir, { recursive: true, force: true, maxRetries: 8, retryDelay: 200 }); } catch { } };
const die = e => { console.error('SPRITE_ERROR', e?.stack || e); clean(); process.exit(1); }; process.on('unhandledRejection', die); process.on('uncaughtException', die);
const url = await new Promise((ok, no) => { let b = ''; setTimeout(() => no('Chrome 시작 시간 초과'), 40000); chrome.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); });
const ws = new WebSocket(url); await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
let id = 0; const wait = new Map(); ws.onmessage = m => { const d = JSON.parse(m.data), w = wait.get(d.id); if (w) { wait.delete(d.id); d.error ? w[1](new Error(JSON.stringify(d.error))) : w[0](d.result); } };
const send = (method, params = {}, sessionId) => new Promise((ok, no) => { wait.set(++id, [ok, no]); ws.send(JSON.stringify({ id, method, params, sessionId })); });
const { targetId } = await send('Target.createTarget', { url: 'about:blank' }), { sessionId: s } = await send('Target.attachToTarget', { targetId, flatten: true });
await send('Page.enable', {}, s); await send('Emulation.setDeviceMetricsOverride', { width: 2000, height: 1000, deviceScaleFactor: 1, mobile: false }, s);
await send('Page.navigate', { url: pathToFileURL(page).href }, s);
const js = async e => (await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }, s)).result.value;
for (let i = 0; i < 200 && !(await js('document.readyState==="complete"&&document.querySelectorAll(".s").length').catch(() => 0)); i++) await new Promise(r => setTimeout(r, 50));
const r = JSON.parse(await js('(async()=>{await Promise.all([...document.fonts].map(f=>f.load()));await document.fonts.ready;return JSON.stringify([...document.querySelectorAll(".s")].map(e=>{const b=e.getBoundingClientRect();return [Math.floor(b.x),Math.floor(b.y),Math.ceil(b.width)+1,Math.ceil(b.height)+1]}))})()'));
const h = Math.max(...r.map(b => b[1] + b[3])) + 4; if (h > 16000) die('글자가 너무 많아요 ' + h);
await send('Emulation.setDeviceMetricsOverride', { width: 2000, height: h, deviceScaleFactor: 1, mobile: false }, s);
await send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } }, s);
const p = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: 0, y: 0, width: 2000, height: h, scale: 1 } }, s);
writeFileSync(out, Buffer.from(p.data, 'base64')); console.log(JSON.stringify({ h, r })); clean(); process.exit(0);
