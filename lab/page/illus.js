// Explanatory diagrams of the TwistLab page. Schematic unless the caption says simulated or measured; every label passes through tr().
// Colours as in app.js: turbulence = blue, billows in a calm layer = aqua, camera = orange, measured = ink.
{ const E = V.E, H = V.H, svgOf = (host, w, h, alt) => E('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': alt, class: 'il' }, host);
  const P = (s, d, c) => E('path', { d, class: c }, s), Ln = (s, x1, y1, x2, y2, c) => E('line', { x1, y1, x2, y2, class: c }, s), Ci = (s, cx, cy, r, c) => E('circle', { cx, cy, r, class: c }, s), Tx = (s, x, y, t, a = {}) => E('text', Object.assign({ x, y }, a), s, t);
  const panel = (grid, title, text) => { const d = H('div', '', grid), host = H('div', '', d), p = H('p', '', d); if (title) { H('b', '', p, title); p.appendChild(document.createTextNode(TL(' ', ''))); } if (text) p.appendChild(document.createTextNode(tr(text))); return host; };
  const poly = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join(''), rnd = LabEngine.rnd(11), pc = v => v === 0 ? '0' : v < .1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : v.toFixed(0);      // percentages as the text writes them
  const camera = (s, x, y, c = 'o') => { P(s, `M${x - 13} ${y - 9}h26v18h-26z`, c + ' fp'); P(s, `M${x + 13} ${y - 5}h9v10h-9`, c + ' fp'); P(s, `M${x - 6} ${y - 9}v-4h8v4`, c); };
  const tripod = (s, x, y, ground, c = 'o') => P(s, `M${x} ${y + 9}v6M${x} ${y + 15}L${x - 12} ${ground}M${x} ${y + 15}L${x + 12} ${ground}M${x} ${y + 15}L${x + 2} ${ground}`, c);
  const eddy = (s, x, y, r, c) => P(s, `M${x + r} ${y}a${r} ${r} 0 1 1 ${-r} ${-r}a${r * .55} ${r * .55} 0 1 1 ${r * .55} ${r * .55}`, c);
  const billows = (s, x0, x1, y, step, c) => { let d = `M${x0} ${y}`; for (let x = x0; x + step <= x1 + 1; x += step) d += `L${x + step * .2} ${y}c${step * .22} 0 ${step * .3} ${-step * .36} ${step * .52} ${-step * .36}c${step * .2} 0 ${step * .22} ${step * .22} ${step * .06} ${step * .27}c${-step * .11} ${step * .03} ${-step * .16} ${-step * .08} ${-step * .08} ${-step * .15}M${x + step * .78} ${y}L${x + step} ${y}`; return P(s, d, c); };
  const bar = (s, x0, x1, y, h, c) => P(s, `M${x0} ${y}H${Math.max(x0, x1 - 4)}a4 4 0 0 1 4 4v${h - 8}a4 4 0 0 1 -4 4H${x0}Z`, c);

  // ---- two kinds of air, each with a simulated streak on the same scale
  { const g = H('div', 'two pan', $('#il-two')), W = 420, Y = 208, K = 34 / 30;
    const mk = (title, text, alt, preset, key, cls, scene) => { const s = svgOf(panel(g, title, text), W, 256, alt); scene(s); Ln(s, 24, 150, 396, 150, 'ol');
      const o = LabEngine.run({ ...LAB.base, ...LAB.PRE[preset] }, 3), n = o.t.length, xs = o.t.map((_, i) => 24 + 360 * i / (n - 1)); Ln(s, 24, Y, 384, Y, 'ol'); P(s, poly(xs, o[key].map(v => Y - Math.max(-36, Math.min(36, v)) * K)), cls);
      P(s, `M398 ${Y - 10 * K}v${20 * K}M394 ${Y - 10 * K}h8M394 ${Y + 10 * K}h8`, 'o2 t1'); Tx(s, 406, Y + 4, '20″'); return s; };
    mk('Turbulence.', 'Random eddies of every size: a jagged line with no beat, at any strength.', 'Random eddies along the line of sight and the jagged streak they draw', 'Beyond nature: 1000 W/m²', 'turb', 'oa', s => {
      for (let i = 0; i < 26; i++) eddy(s, 40 + rnd() * 340, 22 + rnd() * 100, 3 + rnd() ** 2 * 11, 'oa t1'); Ln(s, 24, 128, 396, 30, 'o2 dsh'); });
    mk('A calm layer rolled into billows.', 'Evenly spaced weak lenses: a smooth, regular wave, but only close to the horizon.', 'A row of even billows on the boundary between cold and warm air, and the regular wave they draw', 'Strong inversion aloft, meteor moving sideways', 'wave', 'oy', s => {
      billows(s, 24, 396, 88, 62, 'oy'); Ln(s, 24, 118, 396, 52, 'o2 dsh'); P(s, 'M300 26h52M344 21l8 5l-8 5', 'o2 t1'); P(s, 'M352 124h-52M308 119l-8 5l8 5', 'o2 t1'); Tx(s, 26, 30, 'warm air', { class: 'note' }); Tx(s, 26, 140, 'cold air', { class: 'note' }); }); }

  // ---- frequencies: what a streak records, where the air's motion lies, and the tone of the photographs
  { const host = $('#il-band'), T = D.tone, env = a => [Math.min(...a.map(q => q[0])), Math.max(...a.map(q => q[2])), a.map(q => q[1])];
    const rows = [['a streak records', D.band[0], D.band[1], [], 'ink-f'], ['air near the ground, 85 mm lens', ...env(T['85']), 'air-f'], ['air near the ground, 24 mm lens', ...env(T['24']), 'air-f'], ['the photographs: a pure tone', 17, 20, [], 'cam-f']];
    const F = V.frame(host, { w: PH ? 440 : 760, h: 56 + rows.length * 36, x: [0.5, 2000], xlog: 1, y: [0, rows.length], noY: 1, m: { l: PH ? 178 : 236, r: 16, t: 8, b: 42 }, xt: PH ? [1, 10, 100, 1000] : [1, 3, 10, 30, 100, 300, 1000], xl: 'frequency (Hz, log scale)', alt: 'Frequencies a streak records, the band of the air near the ground and the tone of the photographs' });
    rows.forEach(([n, lo, hi, pk, c], i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / rows.length, a = Math.max(.5, lo), b = Math.min(2000, hi); Tx(F.svg, F.m.l - 12, y + 4, n, { 'text-anchor': 'end', class: 'rowlab' });
      E('rect', { x: F.x(a), y: y - 6, width: Math.max(3, F.x(b) - F.x(a)), height: 12, rx: i === 3 ? 1.5 : 4, class: c }, F.svg); pk.forEach(v => E('circle', { cx: F.x(v), cy: y, r: 5, class: 'dot ink-f' }, F.svg));
      V.hit(E('rect', { x: F.m.l, y: y - 17, width: F.W - F.m.l - F.m.r, height: 34, fill: 'transparent' }, F.svg), n, [[`${f1(lo)} to ${f1(hi)} Hz`, i === 1 || i === 2 ? 'two thirds of the motion' : i ? 'measured' : 'recorded', i === 3 ? 'var(--cam)' : i ? 'var(--air)' : 'var(--meas)'], ...(pk.length ? [[pk.map(f1).join(', ') + ' Hz', 'middle of the band']] : [])]); });
    V.legend(host, [['ink', 'recorded by a streak', 'bx'], ['air', 'two thirds of the motion of the air', 'bx'], ['ink', 'middle of that band', 'pt'], ['cam', 'tone of the four photographs', 'bx']]); }

  // ---- the billow fields of the flow simulation, with a view that meets the layer at 5 degrees
  { const g = H('div', 'three pan', $('#il-billow')), n = FIELDS.nx, m = FIELDS.nz, Z = 3, list = [];
    for (const [k, name] of [['44', 'young'], ['52', 'rolling up'], ['62', 'fully rolled']]) { const c = H('canvas', 'fld', panel(g, name, '')); c.width = n * Z; c.height = m * Z; c.setAttribute('role', 'img'); c.setAttribute('aria-label', TL(`Temperature field of the simulated billows, stage: ${name}`, `模拟涡卷的温度场，阶段：${tr(name)}`));
      const b = atob(FIELDS.th[k]), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); list.push([c, new Int16Array(u.buffer)]); }
    const hex = v => { v = v.trim().replace('#', ''); return [0, 2, 4].map(i => parseInt(v.slice(i, i + 2), 16)); };
    const paint = () => { const cs = getComputedStyle(document.documentElement), warm = hex(cs.getPropertyValue('--soft')), cold = hex(cs.getPropertyValue('--lay')), ink = cs.getPropertyValue('--text-1').trim();
      for (const [c, q] of list) { const x = c.getContext('2d'), im = x.createImageData(n * Z, m * Z), at = (i, j) => q[Math.min(n - 1, i) * m + Math.min(m - 1, j)];
        for (let Y = 0; Y < m * Z; Y++) for (let X = 0; X < n * Z; X++) { const fx = X / Z, fz = (m * Z - 1 - Y) / Z, i = Math.floor(fx), j = Math.floor(fz), a = fx - i, bq = fz - j, v = (at(i, j) * (1 - a) * (1 - bq) + at(i + 1, j) * a * (1 - bq) + at(i, j + 1) * (1 - a) * bq + at(i + 1, j + 1) * a * bq) / 32000, t = Math.max(0, Math.min(1, .5 - v)) * .9, o = 4 * (Y * n * Z + X); for (let k = 0; k < 3; k++) im.data[o + k] = warm[k] + (cold[k] - warm[k]) * t; im.data[o + 3] = 255; }
        x.putImageData(im, 0, 0); const rise = n * Z * Math.tan(5 * Math.PI / 180) * FIELDS.hx / FIELDS.hz / 2; x.strokeStyle = ink; x.lineWidth = 2.5; x.setLineDash([9, 7]); x.beginPath(); x.moveTo(0, m * Z / 2 + rise); x.lineTo(n * Z, m * Z / 2 - rise); x.stroke(); } };
    paint(); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint); }

  // ---- share of streaks that pass the twist test, by lens
  { const host = $('#il-pass'), LN = ['24 mm', '85 mm', '200 mm'], F = V.frame(host, { w: PH ? 440 : 760, h: 210, x: [0, 16], y: [0, 3], noY: 1, m: { l: 70, r: 40, t: 6, b: 42 }, xl: 'streaks that pass the test for a twist (%)', nx: 8, alt: 'Share of streaks that pass the twist test, by lens, in the favourable corner and on random nights with billows' });
    LN.forEach((ln, i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / 3, a = D.passed.corner[i], b = D.passed.random[i]; Tx(F.svg, F.m.l - 12, y + 4.5, ln, { 'text-anchor': 'end', class: 'rowlab' });
      [[a, 'lay-f', -13], [b, 'sub-f', 1]].forEach(([v, c, dy]) => { bar(F.svg, F.x(0), Math.max(F.x(0) + 5, F.x(v)), y + dy, 12, c); Tx(F.svg, Math.max(F.x(0) + 5, F.x(v)) + 6, y + dy + 10, pc(v), { class: 'note' }); });
      V.hit(E('rect', { x: F.m.l, y: y - 22, width: F.W - F.m.l - F.m.r, height: 44, fill: 'transparent' }, F.svg), ln, [[pc(a) + ' %', 'favourable corner', 'var(--lay)'], [pc(b) + ' %', 'random nights with billows', 'var(--text-2)']]); });
    V.legend(host, [['lay', 'favourable corner: strong step, low meteor moving sideways', 'bx'], ['sub', 'random nights with billows in view', 'bx']]); }

  // ---- how rare: one in how many photographed meteors
  { const host = $('#il-odds'), O = D.odds, rows = [['wavy streaks reported', Math.min(...O.reported), Math.max(...O.reported), null, 'ink-f'], ['air-made twist, 200 mm lens', O.a200[2], O.a200[0], O.a200[1], 'lay-f'], ['air-made twist, 85 mm lens', O.a85[2], O.a85[0], O.a85[1], 'lay-f']];
    const F = V.frame(host, { w: PH ? 440 : 760, h: 56 + rows.length * 38, x: [100, 1e6], xlog: 1, y: [0, 3], noY: 1, m: { l: PH ? 160 : 216, r: 22, t: 8, b: 42 }, xl: 'one in this many photographed meteors (log scale)', alt: 'How often wavy streaks are reported and how often the air could make one' });
    rows.forEach(([n, lo, hi, mid, c], i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / 3; Tx(F.svg, F.m.l - 12, y + 4, n, { 'text-anchor': 'end', class: 'rowlab' }); E('rect', { x: F.x(lo), y: y - 6, width: F.x(hi) - F.x(lo), height: 12, rx: 4, class: c, opacity: mid ? .45 : 1 }, F.svg); if (mid) E('circle', { cx: F.x(mid), cy: y, r: 6, class: 'dot ' + c }, F.svg);
      V.hit(E('rect', { x: F.m.l, y: y - 18, width: F.W - F.m.l - F.m.r, height: 36, fill: 'transparent' }, F.svg), n, [...(mid ? [[TL('1 in ', '') + V.fmt(+mid.toPrecision(2)) + TL('', ' 分之一'), 'best estimate', i ? 'var(--lay)' : 'var(--meas)']] : []), [`${V.fmt(+lo.toPrecision(2))} to ${V.fmt(+hi.toPrecision(2))}`, 'range']]); });
    V.legend(host, [['ink', 'reported: 3 of 603 and 2 of about 1,610 photographed meteors', 'bx'], ['lay', 'estimated here, with its range', 'pt']]); }

  // ---- three causes in one frame each
  { const g = H('div', 'three pan', $('#il-signs')), W = 300, Ht = 200, hi = [[40, 34], [96, 58], [150, 26], [214, 50], [262, 30], [70, 84], [236, 88]], lo = [[34, 128], [92, 140], [168, 124], [226, 138], [272, 126]];
    const sky = 'M14 160h36v-9h8v9h40v-14h6v-6h8v6h6v14h52v-8h10v8h44v-12h8v12h44', frame = (title, text, alt, f) => { const s = svgOf(panel(g, title, text), W, Ht, alt); E('rect', { x: 4, y: 4, width: W - 8, height: Ht - 8, rx: 4, class: 'frm' }, s); f(s); return s; };
    const wave = (amp, jag) => { const xs = [...Array(81)].map((_, i) => 50 + i * 2.5), r = LabEngine.rnd(5); let w = 0; return poly(xs, xs.map((_, i) => 108 + (jag ? (w = w * .7 + (r() - .5) * 5.2, w) : amp * Math.sin(i * .44)))); };
    frame('Calm layer.', 'Low stars drawn out up and down. High stars and the skyline stay sharp.', 'Low stars drawn out vertically, high stars and skyline sharp, a regular wave', s => { hi.forEach(([x, y]) => Ci(s, x, y, 1.8, 'f2')); lo.forEach(([x, y]) => Ln(s, x, y - 5, x, y + 5, 'o2 t3')); P(s, sky, 'o'); P(s, wave(6), 'oy'); });
    frame('Turbulence.', 'Low stars slightly blurred in all directions. A jagged line.', 'Low stars slightly blurred, high stars and skyline sharp, a jagged line', s => { hi.forEach(([x, y]) => Ci(s, x, y, 1.8, 'f2')); lo.forEach(([x, y]) => { E('circle', { cx: x, cy: y, r: 4.2, class: 'f2', opacity: .3 }, s); Ci(s, x, y, 1.8, 'f2'); }); P(s, sky, 'o'); P(s, wave(0, 1), 'oa'); });
    frame('Camera moved.', 'Every star in the frame smeared the same way, and the skyline with them.', 'All stars and the skyline smeared in the same direction, a regular wave', s => { [...hi, ...lo].forEach(([x, y]) => Ln(s, x - 4.5, y + 2.2, x + 4.5, y - 2.2, 'o2 t3')); for (const [dx, dy, op] of [[-4.5, 2.2, .3], [4.5, -2.2, .3], [0, 0, 1]]) E('path', { d: sky, class: 'o', opacity: op, transform: `translate(${dx} ${dy})` }, s); P(s, wave(6), 'oc'); }); }

  // ---- the four photographs: the step billows would need, and what the search found against what was measured
  { const g = H('div', 'two', $('#il-photos')), Q = D.photo4, lab = q => `${q.k}, ${q.lens}`;
    { const d = H('div', '', g), F = V.frame(d, { w: 440, h: 230, x: [0, 120], y: [0, 4], noY: 1, m: { l: 84, r: 30, t: 22, b: 42 }, xl: 'temperature step needed (K)', nx: 6, alt: 'Temperature step billows would need for each photograph, against the steps found in nature' });
      E('rect', { x: F.x(0), y: F.m.t, width: F.x(15) - F.x(0), height: F.H - F.m.t - F.m.b, class: 'band lay-b' }, F.g); Tx(F.svg, F.x(0) + 2, F.m.t - 8, 'strong inversions in nature', { class: 'note' });
      Q.forEach((q, i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / 4; Tx(F.svg, F.m.l - 12, y + 4.5, lab(q), { 'text-anchor': 'end', class: 'rowlab' }); bar(F.svg, F.x(0), F.x(q.need), y - 7, 14, 'ink-f'); Tx(F.svg, F.x(q.need) + 6, y + 4.5, Math.round(q.need), { class: 'note' });
        V.hit(E('rect', { x: F.m.l, y: y - 17, width: F.W - F.m.l - F.m.r, height: 34, fill: 'transparent' }, F.svg), TL('Photo ' + q.k, '照片 ' + q.k), [[Math.round(q.need) + ' K', 'step needed, best case', 'var(--meas)'], ['0.5 to 15 K', 'steps measured in nature', 'var(--lay)']]); }); }
    { const d = H('div', '', g), F = V.frame(d, { w: 440, h: 230, x: [0, 30], y: [0, 4], noY: 1, m: { l: 84, r: 30, t: 22, b: 42 }, xl: 'swing (″)', nx: 6, alt: 'Largest regular wave that billows gave in the search, against the swing measured in each photograph' });
      Q.forEach((q, i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / 4; Tx(F.svg, F.m.l - 12, y + 4.5, lab(q), { 'text-anchor': 'end', class: 'rowlab' });
        [[q.swing, 'ink-f', -13, 0], [q.best, 'lay-f', 1, 1]].forEach(([v, c, dy, nd]) => { bar(F.svg, F.x(0), Math.max(F.x(0) + 5, F.x(v)), y + dy, 12, c); Tx(F.svg, Math.max(F.x(0) + 5, F.x(v)) + 6, y + dy + 10, v.toFixed(nd), { class: 'note' }); });
        V.hit(E('rect', { x: F.m.l, y: y - 20, width: F.W - F.m.l - F.m.r, height: 40, fill: 'transparent' }, F.svg), TL('Photo ' + q.k, '照片 ' + q.k), [[q.swing.toFixed(0) + '″', 'measured swing', 'var(--meas)'], [q.best.toFixed(1) + '″', 'largest regular wave from billows', 'var(--lay)']]); });
      V.legend(d, [['ink', 'measured swing', 'bx'], ['lay', 'largest regular wave from billows', 'bx']]); } }

  // ---- how to catch one: the scene, numbered like the list below it
  { const s = svgOf($('#il-catch'), 760, 250, 'Two cameras with long lenses aimed just above a flat horizon, a flat sheet of mist under an inversion, and a meteor flying sideways low in the sky, numbered 1 to 5'), G = 214;
    P(s, `M16 ${G}H744`, 'o2'); for (let x = 30; x < 744; x += 22) Ln(s, x, G, x - 6, G + 6, 'ol');
    P(s, 'M250 196q60 -5 120 0t120 0t120 0t110 -2', 'oy t1'); P(s, 'M290 186q70 -4 140 0t140 0t130 1', 'oy t1'); billows(s, 300, 700, 150, 50, 'oy');      // flat mist, and billows on the inversion above it
    P(s, 'M400 98q14 -7 28 0t28 0t28 0t28 0t28 0t28 0t28 0t28 0t28 0', 'o t3'); Ci(s, 652, 98, 4, 'fi'); P(s, 'M388 98h-22M394 92h-16', 'o2 t1');          // a meteor flying sideways
    for (const [x, y] of [[150, 30], [260, 52], [420, 24], [540, 46], [690, 30], [610, 14], [330, 16]]) Ci(s, x, y, 1.6, 'f2');
    for (const x of [70, 160]) { camera(s, x, 170); P(s, `M${x + 22} 168h12v4h-12`, 'o fp'); tripod(s, x, 170, G); Ln(s, x + 36, 168, 396, 104, 'o2 dsh t1'); }
    P(s, 'M92 228h46M98 224l-6 4l6 4M132 224l6 4l-6 4', 'o2 t1');
    for (const [n, x, y] of [[1, 730, 150], [2, 730, 198], [3, 678, 80], [4, 44, 140], [5, 115, 240]]) { Ci(s, x, y, 11, 'fi'); E('text', { x, y: y + 4.5, 'text-anchor': 'middle', class: 'bn' }, s, String(n)); }
    if (PH) $('#il-catch').before(H('p', 'swipe', null, 'Swipe the chart sideways to see the rest.')); }

  // ---- how the model is put together
  { const s = svgOf($('#il-model'), 760, 216, 'Flow of the model: heat and wind give random eddies through surface-layer theory, a temperature step and shear give billows through a flow solver, a ray tracer turns both into a streak, and a test decides whether it is twisted');
    const box = (x, y, w, h, lines, c) => { E('rect', { x, y, width: w, height: h, rx: 8, class: c }, s); lines.forEach((t, i) => Tx(s, x + w / 2, y + h / 2 + 4.5 + (i - (lines.length - 1) / 2) * 16, t, { 'text-anchor': 'middle', class: 'note' })); };
    const arrow = (x1, y1, x2, y2) => { P(s, `M${x1} ${y1}L${x2} ${y2}`, 'o2'); const a = Math.atan2(y2 - y1, x2 - x1); P(s, `M${x2} ${y2}L${x2 - 8 * Math.cos(a - .45)} ${y2 - 8 * Math.sin(a - .45)}M${x2} ${y2}L${x2 - 8 * Math.cos(a + .45)} ${y2 - 8 * Math.sin(a + .45)}`, 'o2'); };
    box(8, 22, 150, 52, ['heat from the ground', 'wind'], 'frm'); arrow(160, 48, 184, 48); box(186, 22, 138, 52, ['surface-layer', 'theory'], 'o'); arrow(326, 48, 350, 48); box(352, 22, 112, 52, ['random eddies'], 'oa');
    box(8, 140, 150, 52, ['temperature step', 'wind shear'], 'frm'); arrow(160, 166, 184, 166); box(186, 140, 138, 52, ['flow solver'], 'o'); arrow(326, 166, 350, 166); box(352, 140, 112, 52, ['billows'], 'oy');
    arrow(466, 54, 498, 88); arrow(466, 160, 498, 126); box(500, 74, 118, 66, ['ray tracer', 'on a round Earth'], 'o'); arrow(620, 107, 644, 107); box(646, 74, 106, 66, ['twist test', 'on the streak'], 'o');
    if (PH) $('#il-model').before(H('p', 'swipe', null, 'Swipe the chart sideways to see the rest.')); }
}
