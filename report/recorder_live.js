// Live part of the strip-chart recorder (drawing: recorder/build.mjs -> recorder.json). Runs inside one function together with the kit, see build.py.
// Model: the pen swings sideways at 20 Hz (shown 12.5 times slower); the paper passes at the speed of the light source. One wave is speed / frequency long.
const host = document.querySelector('#il-recorder');
if (host) {
  const P = REC.P, C = REC.c, F_REAL = 20, F_SHOW = 1.6, W_MIN = 0.004, W_MAX = 4.2, W_SEEN = 0.4, UNITS = 22 / 12.6, LEN = C.END_X - C.PEN_X, BIN = 0.35;
  const STOPS = [[W_MIN, TL('star on a fixed tripod', '固定三脚架上的恒星')], [0.15, TL('satellite', '卫星')], [W_MAX, TL('meteor', '流星')]].map(([w, n]) => ({ w, n, u: Math.log(w / W_MIN) / Math.log(W_MAX / W_MIN) }));
  const TXT = { fig: TL('85 mm lens · camera swinging at 20 Hz', '85 mm 镜头 · 相机以 20 Hz 摆动'), title: TL('Strip-chart recorder', '走纸记录仪'), hint: TL('Move across to set the paper speed', '左右移动以设定走纸速度'), readout: '',
    key1: TL('Pen: the image, swinging sideways with the camera, shown 12 times slower', '笔：星像，随相机横向摆动，放慢 12 倍显示'), key2: TL('Paper: passes under the pen as fast as the light crosses the sky', '纸：以光点划过天空的速度从笔下走过'),
    caption: TL('The same swing of the pen draws a wave only if the paper moves fast enough. A meteor at 4.2° per second pulls it out into waves 12.6′ long. A satellite at 0.15° per second packs them closer than the line is wide. A star on a fixed tripod hardly moves the paper at all: the swing only makes its image wider. The sideways scale is magnified.', '笔的摆动相同，但只有纸走得够快才画得出波。每秒 4.2° 的流星把它拉成 12.6′ 长的波。每秒 0.15° 的卫星画出的波比线本身的宽度还密。固定三脚架上的恒星几乎不带动纸：摆动只会使它的像变宽。横向比例经过放大。'),
    label: TL('A strip-chart recorder: paper runs from a supply roll over a platen to a take-up roll, under a pen that swings sideways on a sprung carriage. A slider sets the paper speed.', '一台走纸记录仪：纸从供纸卷经过台面走向收纸卷，上方是一支装在弹簧滑座上横向摆动的笔。滑块设定走纸速度。'),
    aria: TL('Paper speed of the recorder: arrow keys step between star, satellite and meteor', '记录仪的走纸速度：用方向键在恒星、卫星和流星之间切换') };
  const wrap = document.createElement('div'); wrap.className = 'iso'; wrap.innerHTML = REC.plate.replace(/%%(\w+)%%/g, (_, k) => TXT[k]); host.appendChild(wrap);
  const dark = matchMedia('(prefers-color-scheme: dark)'), theme = () => wrap.setAttribute('data-theme', dark.matches ? 'dark' : 'light'); theme(); dark.addEventListener('change', theme);
  const stage = wrap.querySelector('.iso-stage'), svg = stage.querySelector('svg'), part = n => svg.querySelector(`[data-part="${n}"]`), readout = wrap.querySelector('[data-readout]'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const el = { grid: part('grid').firstElementChild, trace: part('trace'), car: part('carriage'), slider: part('slider'), c0b: part('c0b'), c0f: part('c0f'), c1b: part('c1b'), c1f: part('c1f') };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), speedOf = u => W_MIN * (W_MAX / W_MIN) ** u, waveOf = w => w * 60 / F_REAL;          // wave in arcminutes
  let u = 1, target = 1, S = 0, phase = 0, y = 0, nodes = [], frame = 0, last = 0, clock = 0, touring = true, visible = false, idle = 0;
  // the trace: one node per 0.35 units of paper, each with the pen position on entry, its extremes and on exit
  const record = () => { const n = nodes[nodes.length - 1]; if (n && S - n.s < BIN) { n.lo = Math.min(n.lo, y); n.hi = Math.max(n.hi, y); n.b = y; } else nodes.push({ s: S, a: y, lo: y, hi: y, b: y }); while (nodes.length && S - nodes[0].s > LEN) nodes.shift(); };
  const exposure = w => { nodes = []; S = 0; phase = 0; y = 0; const lam = waveOf(w) * UNITS, long = Math.min(LEN, w * 6 * 60 * UNITS);        // what a six-second exposure leaves, for readers who asked for no motion
    for (let d = long; d >= 0; d -= BIN) { const p = -2 * Math.PI * d / lam, v = C.AMP * Math.sin(p); nodes.push(lam > 4 * BIN ? { s: -d, a: v, lo: v, hi: v, b: v } : { s: -d, a: 0, lo: -C.AMP, hi: C.AMP, b: 0 }); } };
  const coilAt = (from, to) => coil(from, to, [C.RAIL_X, C.COIL_Z], C.COIL_R, Math.max(4, Math.round((C.POST_IN - C.CAR) / 3.6)), 'y', P);
  const say = w => { const lam = waveOf(w), near = STOPS.find(s => Math.abs(s.u - u) < 0.035), sp = w >= 1 ? w.toFixed(1) : w >= 0.1 ? w.toFixed(2) : w.toFixed(3), wl = lam >= 1 ? lam.toFixed(1) + '′' : (lam * 60).toFixed(lam * 60 < 10 ? 1 : 0) + '″';
    return (near ? near.n + ' · ' : '') + sp + '°/s · ' + (w >= W_SEEN ? TL('one wave ', '一个波长 ') + wl : TL('one wave ', '一个波长 ') + wl + TL(': only widens', '：只会变宽')); };
  function draw() {
    const pts = []; for (const n of nodes) { const x = C.PEN_X + (S - n.s); if (x > C.END_X) continue; pts.push([x, n.a]); if (n.lo !== n.a) pts.push([x, n.lo]); if (n.hi !== n.lo) pts.push([x, n.hi]); if (n.b !== n.hi) pts.push([x, n.b]); } pts.push([C.PEN_X, y]);
    el.trace.setAttribute('d', pts.length > 1 ? onTop(pts, C.PZ, P) : '');
    { let g = ''; for (let x = C.X0 + ((S % C.GRID) + C.GRID) % C.GRID; x < C.END_X; x += C.GRID) if (x > C.X0 + 0.4) g += lineOnTop([x, -C.HALF], [x, C.HALF], C.PZ, P); el.grid.setAttribute('d', g); } el.car.setAttribute('transform', translateAlong(P, [0, y, 0])); el.slider.setAttribute('transform', translateAlong(P, [u * C.TRAVEL, 0, 0]));
    const a = coilAt(-C.POST_IN, y - C.CAR), b = coilAt(y + C.CAR, C.POST_IN); el.c0b.setAttribute('d', a.back); el.c0f.setAttribute('d', a.front); el.c1b.setAttribute('d', b.back); el.c1f.setAttribute('d', b.front);
    const text = say(speedOf(u)); if (readout.textContent !== text) readout.textContent = text;
  }
  const describe = () => { const i = STOPS.reduce((best, s, j) => Math.abs(s.u - target) < Math.abs(STOPS[best].u - target) ? j : best, 0); stage.setAttribute('aria-valuenow', String(i)); stage.setAttribute('aria-valuetext', STOPS[i].n + ', ' + say(STOPS[i].w)); };
  const tourAt = t => { const q = t % 17; return STOPS[q < 6.5 ? 2 : q < 11.5 ? 1 : 0].u; };
  function tick(now) {
    const dt = last ? Math.min((now - last) / 1000, 1 / 30) : 1 / 60; last = now;
    if (touring) { clock += dt; target = tourAt(clock); }
    u += (target - u) * (1 - Math.exp(-dt / 0.3)); if (Math.abs(target - u) < 1e-4) u = target;
    for (let i = 0; i < 2; i++) { S += waveOf(speedOf(u)) * UNITS * F_SHOW * dt / 2; phase += 2 * Math.PI * F_SHOW * dt / 2; y = C.AMP * Math.sin(phase); record(); }      // two samples per frame keep the fastest wave smooth
    draw(); frame = visible ? requestAnimationFrame(tick) : 0;
  }
  const run = () => { if (still.matches) { u = target; exposure(speedOf(u)); draw(); return; } if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
  const steer = next => { touring = false; target = clamp(next, 0, 1); describe(); clearTimeout(idle); idle = setTimeout(() => { if (!still.matches && !stage.matches(':focus-visible')) { touring = true; clock = 0; } }, 3600); run(); };
  new IntersectionObserver(entries => { visible = entries[entries.length - 1].isIntersecting; if (visible) run(); }, { rootMargin: '120px 0px' }).observe(stage);
  stage.addEventListener('pointermove', ev => { if (ev.pointerType === 'touch' && !ev.isPrimary) return; const b = svg.getBoundingClientRect(); steer(((ev.clientX - b.left) / b.width - 0.18) / 0.64); });
  stage.addEventListener('pointerdown', ev => { const b = svg.getBoundingClientRect(); steer(((ev.clientX - b.left) / b.width - 0.18) / 0.64); });
  stage.addEventListener('keydown', ev => { const here = STOPS.reduce((best, s, j) => Math.abs(s.u - target) < Math.abs(STOPS[best].u - target) ? j : best, 0); let to = null;
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowUp') to = Math.min(2, here + 1); if (ev.key === 'ArrowLeft' || ev.key === 'ArrowDown') to = Math.max(0, here - 1); if (ev.key === 'Home') to = 0; if (ev.key === 'End') to = 2; if (to === null) return; ev.preventDefault(); steer(STOPS[to].u); });
  still.addEventListener('change', () => { touring = !still.matches; run(); });
  if (still.matches) touring = false; exposure(W_MAX); describe(); draw();
}
