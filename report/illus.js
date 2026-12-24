// Explanatory diagrams. They are schematic unless their caption says otherwise; panels that use measured data say so. Every label passes through tr().
{ const E = V.E, H = V.H, svgOf = (host, w, h, alt) => E('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': alt, class: 'il' }, host);
  const P = (s, d, c) => E('path', { d, class: c }, s), Ln = (s, x1, y1, x2, y2, c) => E('line', { x1, y1, x2, y2, class: c }, s), Ci = (s, cx, cy, r, c) => E('circle', { cx, cy, r, class: c }, s), Tx = (s, x, y, t, a = {}) => E('text', Object.assign({ x, y }, a), s, t);
  const panel = (grid, title, text) => { const d = H('div', '', grid), host = H('div', '', d), p = H('p', '', d); if (title) { H('b', '', p, title); p.appendChild(document.createTextNode(TL(' ', ''))); } if (text) p.appendChild(document.createTextNode(tr(text))); return host; };
  const poly = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join('');
  const camera = (s, x, y, c = 'o') => { P(s, `M${x - 13} ${y - 9}h26v18h-26z`, c + ' fp'); P(s, `M${x + 13} ${y - 5}h9v10h-9`, c + ' fp'); P(s, `M${x - 6} ${y - 9}v-4h8v4`, c); };      // body, lens, finder
  const tripod = (s, x, y, ground, c = 'o') => { P(s, `M${x} ${y + 9}v6M${x} ${y + 15}L${x - 13} ${ground}M${x} ${y + 15}L${x + 13} ${ground}M${x} ${y + 15}L${x + 2} ${ground}`, c); };

  // ---- verdict table: a trace of the measured offset and a confidence mark in every row
  document.querySelectorAll('td.sp').forEach(td => { const k = td.dataset.k, m = D.meteors[k], s = m ? null : D.sat[k], xs = m ? m.t : s.t, ys = m ? m.y : s.y, x0 = m ? -20 : 0, x1 = m ? 700 : 3.85, r = m ? 48 : 6, W = 140, Ht = 34, g = svgOf(td, W, Ht, TL('Measured sideways offset along the streak', '沿迹线测得的横向偏移'));
    Ln(g, 0, Ht / 2, W, Ht / 2, 'ol'); let d = '', pen = false; for (let i = 0; i < xs.length; i++) { const v = ys[i]; if (v == null || !isFinite(v) || (i && m && xs[i] - xs[i - 1] > 14)) pen = false; if (v == null || !isFinite(v)) continue; d += (pen ? 'L' : 'M') + ((xs[i] - x0) / (x1 - x0) * W).toFixed(1) + ' ' + (Ht / 2 - Math.max(-r, Math.min(r, v)) / r * (Ht / 2 - 2)).toFixed(1); pen = true; } P(g, d, 'o t1'); });
  document.querySelectorAll('i.conf').forEach(e => { const c = +e.dataset.c; for (let i = 1; i <= 3; i++) H('b', c >= i ? 'on' : c > i - 1 ? 'half' : '', e); e.setAttribute('role', 'img'); e.setAttribute('aria-label', TL(`Confidence ${c} of 3`, `把握 ${c}/3`)); });

  // ---- where a twist can be made
  { const s = svgOf($('#il-suspects'), 760, 236, 'A meteor, the air along the line of sight, the lens and the camera on its tripod, numbered 1 to 4'), G = 212;
    Ln(s, 16, G, 744, G, 'o2'); for (let x = 30; x < 744; x += 22) Ln(s, x, G, x - 6, G + 6, 'ol');
    Ln(s, 112, 157, 664, 52, 'o2 dsh');                                                             // line of sight
    P(s, 'M700 14L669 60', 'o t3'); P(s, 'M707 20L690 45M693 10L683 25', 'o2 t1'); Ci(s, 667, 63, 4, 'fi');      // meteor and a turning arrow
    P(s, poly([...Array(71)].map((_, i) => 250 + i * 5), [...Array(71)].map((_, i) => 122 + 5 * Math.sin(i * 0.55) * Math.min(1, i / 8, (70 - i) / 8))), 'oa');   // a billowing layer
    for (const [x, y, r] of [[330, 84, 9], [372, 100, 6], [418, 70, 10], [470, 88, 7], [505, 58, 8], [548, 82, 6], [300, 106, 5]]) P(s, `M${x + r} ${y}a${r} ${r} 0 1 1 ${-r} ${-r}a${r * .55} ${r * .55} 0 1 1 ${r * .55} ${r * .55}`, 'oa t1');   // eddies
    camera(s, 88, 164); tripod(s, 88, 164, G);
    for (const dx of [0, 7, 14]) P(s, `M${120 + dx} ${150 - dx * .4}q4 -5 0 -10q-4 -5 0 -10`, 'oa t1');                 // warm air at the lens
    P(s, 'M66 152q-7 12 0 24M58 148q-10 16 0 32M112 176q7 -6 6 -14', 'oc'); P(s, 'M118 180q10 -9 9 -20', 'oc');          // the camera shakes
    for (const [n, x, y] of [[1, 716, 44], [2, 430, 40], [3, 150, 112], [4, 40, 132]]) { Ci(s, x, y, 11, 'fi'); E('text', { x, y: y + 4.5, 'text-anchor': 'middle', class: 'bn' }, s, String(n)); } }

  // ---- what each test says
  { const host = $('#il-score'), W = PH ? 440 : 760, lab = PH ? 150 : 250, top = 34, rh = 40, cw = (W - lab - 10) / 4;
    const T = [['1. Size', ['s', 's', 's', 's'], ['Wave 3 to 5 times larger than the worst air tried']],
      ['2. Stars', ['s', 's', 'n', 'n'], ['Stars widened sideways as much as the meteor; the skyline too', 'Stars widened sideways as much as the meteor; two peaks', 'Tracking camera: the stars carry no clock']],
      ['3. Rhythm', ['w', 'w', 'w', 'w'], ['Same camera, same beat in both frames', 'Same camera, same beat in both frames', 'Same camera, same beat at very different speeds']],
      ['4. Sharpness', ['s', 'w', 'w', 'n'], ['Air this strong would also thicken the streak', 'No simulated random-air trail was as regular', 'No simulated random-air trail was as regular', 'About 1 in 100 random-air trails is as regular']],
      ['5. Direction and spacing', ['s', 's', 'a', 'a'], ['A level layer would bunch the waves; they keep their length', 'A level layer would bunch the waves; they keep their length', 'A layer wave fits slightly better; only the size excludes it']]];
    const NM = { s: 'shows a camera or rules out air', w: 'points to the camera', n: 'cannot tell', a: 'leans towards a layer of air' }, why = (r, i) => r[2][Math.min(i, r[2].length - 1)];
    const s = svgOf(host, W, top + rh * T.length + 6, 'What each of the five tests says about each of the four meteors');
    KEYS.forEach((k, i) => Tx(s, lab + (i + .5) * cw, 18, `${NAME[k].slice(-1)}, ${LENS[k]}`, { 'text-anchor': 'middle', class: 'rowlab' }));
    T.forEach((r, j) => { const y = top + (j + .5) * rh; Ln(s, 0, y - rh / 2, W, y - rh / 2, 'ol'); Tx(s, 4, y + 4.5, PH && j === 4 ? '5. Direction' : r[0], { class: 'rowlab' });
      r[1].forEach((q, i) => { const x = lab + (i + .5) * cw; if (q === 's') Ci(s, x, y, 9, 'fc'); else if (q === 'w') Ci(s, x, y, 4.5, 'fc'); else if (q === 'n') Ci(s, x, y, 7, 'o2'); else E('rect', { x: x - 6.5, y: y - 6.5, width: 13, height: 13, transform: `rotate(45 ${x} ${y})`, class: 'fa' }, s);
        V.hit(E('rect', { x: x - cw / 2, y: y - rh / 2, width: cw, height: rh, fill: 'transparent' }, s), `${tr(NAME[KEYS[i]])}, ${tr(r[0]).replace(/^\d\. ?/, '')}`, [[tr(NM[q]), '', q === 'a' ? 'var(--air)' : q === 'n' ? 'var(--text-2)' : 'var(--cam)'], [tr(why(r, i)), '']]); }); });
    Ln(s, 0, top + rh * T.length, W, top + rh * T.length, 'ol');
    const l = H('div', 'legend', host); for (const [c, n] of [['sc-s', NM.s], ['sc-w', NM.w], ['sc-n', NM.n], ['sc-a', NM.a]]) { const e = H('span', '', l); H('i', c, e); e.appendChild(document.createTextNode(tr(n))); }
    V.table(host, ['Test', ...KEYS.map(q => NAME[q])], T.map(r => [r[0], ...r[1].map((q, i) => tr(NM[q]) + TL(': ', '：') + tr(why(r, i)))]), 'Show the reasons'); }

  // ---- stars as slow clocks: simulated images on the pixel grid of the 85 mm frames
  { const g = H('div', 'three pan', $('#il-stars')), N = 13, Z = 18, draw = (host, amp, fwhm) => { const c = H('canvas', 'sky', host); c.width = c.height = N * Z; c.setAttribute('role', 'img'); const x = c.getContext('2d'), I = new Float64Array(N * N), sg = fwhm / 2.3548, n = 720;
        for (let t = 0; t < n; t++) { const u = (t + .5) / n, sx = N / 2 + amp * Math.sin(2 * Math.PI * 120 * u + 1), sy = N / 2 - 2.5 + 5 * u; for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { let v = 0; for (const a of [.25, .75]) for (const b of [.25, .75]) v += Math.exp(-((i + a - sx) ** 2 + (j + b - sy) ** 2) / (2 * sg * sg)); I[j * N + i] += v / (sg * sg); } }
        const mx = 4 * n / (.65 * .65) * .5; for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const v = Math.min(1, I[j * N + i] / mx) ** .6; x.fillStyle = `rgb(${Math.round(10 + 235 * v)},${Math.round(14 + 236 * v)},${Math.round(26 + 229 * v ** .8)})`; x.fillRect(i * Z, j * Z, Z, Z); }
        x.strokeStyle = 'rgba(255,255,255,.07)'; x.lineWidth = 1; for (let i = 1; i < N; i++) { x.beginPath(); x.moveTo(i * Z + .5, 0); x.lineTo(i * Z + .5, N * Z); x.moveTo(0, i * Z + .5); x.lineTo(N * Z, i * Z + .5); x.stroke(); } return c; };
    draw(panel(g, 'Still camera', 'The star drifts five pixels in six seconds.'), 0, 1.5).setAttribute('aria-label', tr('Still camera'));
    draw(panel(g, 'Camera swinging sideways', 'Wider sideways only, with two ridges. Swing as in frame B.'), 1.8, 1.5).setAttribute('aria-label', tr('Camera swinging sideways'));
    draw(panel(g, 'Air bad enough to bend the streak', 'Wider in every direction, and fainter.'), 0, 3.1).setAttribute('aria-label', tr('Air bad enough to bend the streak')); }

  // ---- a level layer: geometry, the wave it would draw, and how much each idea explains
  { const g = H('div', 'three', $('#il-layer')), W = 330, Ht = 236;
    { const s = svgOf(H('div', '', g), W, Ht, 'A level layer seen from a camera: equal ripples subtend smaller angles towards the horizon'), cx = 34, cy = 204, ly = 62, R = 74; Ln(s, 14, cy + 9, 320, cy + 9, 'o2'); camera(s, cx - 6, cy - 2);
      P(s, poly([...Array(59)].map((_, i) => 28 + i * 5), [...Array(59)].map((_, i) => ly - 3.5 * Math.cos((i * 5 - 34) / 34 * 2 * Math.PI))), 'oa');
      for (let i = 1; i <= 8; i++) { const x = 62 + (i - 1) * 34 + 6, a = Math.atan2(cy - ly, x - cx); Ln(s, cx, cy, x, ly + 3.5, 'ol'); Ci(s, x, ly + 3.5, 2.6, 'fa'); Ci(s, cx + R * Math.cos(a), cy - R * Math.sin(a), 3, 'fi'); }
      P(s, poly([...Array(25)].map((_, i) => cx + R * Math.cos(1.25 - i * .04)), [...Array(25)].map((_, i) => cy - R * Math.sin(1.25 - i * .04))), 'o2 t1'); Tx(s, 180, 36, 'level layer, equal ripples', { 'text-anchor': 'middle', class: 'note' }); Tx(s, 128, 176, 'unequal angles at the camera', { class: 'note' }); }
    { const s = svgOf(H('div', '', g), W, Ht, 'The wave a level layer would draw along meteor A, with waves bunching towards the horizon, above the measured wave, which keeps its length'), m = D.meteors['1dx'], K = D.K['1dx'], x0 = 16, x1 = 314, r = -K.shrink_predicted, c = (1 / (1 - r) - 1) / 2, n = K.cycles['wave in a flat air layer'];
      const xs = [...Array(300)].map((_, i) => x0 + (x1 - x0) * i / 299); P(s, poly(xs, xs.map((_, i) => { const u = i / 299; return 66 - 20 * Math.sin(2 * Math.PI * n * (u + c * u * u) / (1 + c)); })), 'oa');
      const t0 = m.t[0], t1 = m.t[m.t.length - 1]; let d = '', pen = false; m.t.forEach((t, i) => { if (i && t - m.t[i - 1] > 14) pen = false; d += (pen ? 'L' : 'M') + (x0 + (x1 - x0) * (t - t0) / (t1 - t0)).toFixed(1) + ' ' + (158 - Math.max(-44, Math.min(44, m.y[i])) * .62).toFixed(1); pen = true; }); P(s, d, 'o');
      Tx(s, x0, 22, 'a level layer would draw', { class: 'note' }); Tx(s, x0, 116, 'measured, meteor A', { class: 'note' }); P(s, `M${x0} 214H${x1}M${x1 - 7} 209.5l7 4.5l-7 4.5`, 'o2 t1'); Tx(s, (x0 + x1) / 2, 232, 'time along the streak, towards the horizon', { 'text-anchor': 'middle' }); }
    { const d = H('div', '', g), F = V.frame(d, { w: W, h: Ht, x: [0, 100], y: [0, 4], noY: 1, m: { l: 30, r: 34, t: 6, b: 42 }, xl: 'share of the motion explained (%)', nx: 4, alt: 'Share of the measured motion explained by a steady beat and by a level-layer wave' });
      KEYS.forEach((k, i) => { const y = F.m.t + (i + .5) * (F.H - F.m.t - F.m.b) / 4, e = D.K[k].explained, a = 100 * e['constant beat in time'], b = 100 * e['wave in a flat air layer']; Tx(F.svg, F.m.l - 10, y + 4.5, NAME[k].slice(-1), { 'text-anchor': 'end', class: 'rowlab' });
        [[a, 'cam-f', -10], [b, 'air-f', 2]].forEach(([v, c, dy]) => { P(F.svg, `M${F.x(0)} ${y + dy}H${F.x(v) - 4}a4 4 0 0 1 4 4a4 4 0 0 1 -4 4H${F.x(0)}Z`, c); Tx(F.svg, F.x(v) + 5, y + dy + 8, Math.round(v), { class: 'note' }); });
        V.hit(E('rect', { x: F.m.l, y: y - 18, width: F.W - F.m.l - F.m.r, height: 36, fill: 'transparent' }, F.svg), NAME[k], [[Math.round(a) + ' %', 'steady beat', 'var(--cam)'], [Math.round(b) + ' %', 'wave in a level layer', 'var(--air)']]); });
      V.legend(d, [['cam', 'steady beat', 'bx'], ['air', 'wave in a level layer', 'bx']]); } }

  // ---- shadow bands and streaks read the same wavefront differently
  { const g = H('div', 'two pan', $('#il-bands')), W = 420, Ht = 232, wf = x => 46 + 9 * Math.sin((x - 30) / 54), sl = x => 9 / 54 * Math.cos((x - 30) / 54), xs = [...Array(73)].map((_, i) => 30 + i * 5);
    { const s = svgOf(panel(g, 'Shadow bands:', 'curved parts of the wavefront gather or spread the light, and the ground shows bright and dark bands.'), W, Ht, 'A rippled wavefront whose rays converge and diverge on the ground, making bright and dark bands'), hit = new Array(36).fill(0);
      for (let x = 36; x <= 386; x += 10) { const y = wf(x), xe = x - sl(x) * 300, b = Math.floor((xe - 30) / 10); if (b < 0 || b > 35) continue; Ln(s, x, y, xe, 198, 'o2 t1'); hit[b]++; }
      P(s, poly(xs, xs.map(wf)), 'oa t3'); E('rect', { x: 30, y: 200, width: 360, height: 16, rx: 2, class: 'gnd' }, s); hit.forEach((n, b) => { if (n) E('rect', { x: 30 + b * 10, y: 200, width: 10, height: 16, class: 'lgt', opacity: Math.min(1, n * .26) }, s); }); Tx(s, 30, 22, 'wavefront', { class: 'note' }); Tx(s, 394, 212, 'ground', { class: 'note' }); }
    { const s = svgOf(panel(g, 'Streak:', 'a lens sees only the local tilt of the wavefront, and the whole image shifts sideways.'), W, Ht, 'A lens under a tilted part of the wavefront: its image point shifts sideways on the sensor'), cx = 200, t = sl(cx), fx = cx - 2 - t * 330;
      P(s, poly(xs, xs.map(wf)), 'oa t3'); for (const dx of [-30, 0, 30]) Ln(s, cx + dx, wf(cx + dx), cx - 2 + dx - t * 60, 114, 'o2 t1');
      P(s, `M${cx - 40} 118L${fx} 200L${cx + 36} 118`, 'o2 t1'); Ln(s, cx - 2, 124, cx - 2, 200, 'o2 t1 dsh'); P(s, `M${cx - 42} 118q40 -13 80 0q-40 13 -80 0Z`, 'o fp');
      Ln(s, cx - 90, 200, cx + 90, 200, 'o t3'); Ci(s, cx - 2, 200, 3.2, 'o2 fp'); Ci(s, fx, 200, 4.5, 'fc'); P(s, `M${cx - 2} 214H${fx}M${fx - 6} 210l6 4l-6 4`, 'oc');
      Tx(s, 30, 22, 'wavefront', { class: 'note' }); Tx(s, cx + 48, 122, 'lens', { class: 'note' }); Tx(s, cx + 98, 204, 'sensor', { class: 'note' }); } }

  // ---- earlier reports
  { const host = $('#il-time'), g = H('div', 'tl', host), L = [['1957', 'Whipple and Jacchia', 'A camera shaken by its shutter can give a trail “a sinuous trajectory”.', 'c', 's-whipple'], ['1958', 'Hawkins and Whipple', 'Seeing moves a meteor trail by about one arcsecond.', 'a', 's-hawkins'], ['2005', 'NASA APOD', 'A twisted meteor, explained by an uneven, rotating body.', 'i', 's-apod'], ['2010', 'NASA APOD', 'Another one: “No one is sure.”', 'n', 's-apod'], ['2017', 'Lodriguss', 'A satellite trail zigzags after the mirror flips and settles within a second, like T1.', 'c', 's-lod'], ['2022', 'IMO handbook', 'A wavy meteor ten seconds after a straight one; the authors rule out vibration.', 'i', 's-imo']];
    for (const [y, who, what, c, id] of L) { const d = H('div', 'tl-' + c, g), a = H('a', '', H('h4', '', d), y); a.href = '#' + id; H('div', 'who', d, who); H('p', '', d, what); }
    const l = H('div', 'legend', host); for (const [c, n] of [['pt bg-cam', 'blames the camera'], ['pt bg-air', 'blames the air'], ['pt bg-meas', 'sees a real twist'], ['pto', 'undecided']]) { const e = H('span', '', l); H('i', c, e); e.appendChild(document.createTextNode(tr(n))); } }

  // ---- the two-camera test
  { const g = H('div', 'four pan', $('#il-twocam')), W = 200, Ht = 168, stars = [[22, 30], [70, 52], [34, 92], [66, 126], [18, 140], [58, 18]], wave = (ph, amp, rough) => { const ys = [...Array(61)].map((_, i) => 14 + i * 2.33), xs = ys.map((y, i) => 44 + (rough ? amp * (Math.sin(i * .31 + ph) * .6 + Math.sin(i * .83 + ph * 2.3) * .5 + Math.sin(i * .12 + ph * .7) * .7) : amp * Math.sin(i * .62 + ph))); return ys.map((y, i) => (i ? 'L' : 'M') + xs[i].toFixed(1) + ' ' + y.toFixed(1)).join(''); };
    const two = (host, alt, a, b, guides) => { const s = svgOf(host, W, Ht, alt); [0, 104].forEach((x, i) => { const f = E('g', { transform: `translate(${x + 4} 4)` }, s); E('rect', { x: 0, y: 0, width: 88, height: 160, rx: 4, class: 'frm' }, f); stars.forEach(([u, v]) => Ci(f, u, v, 1.6, 'f2')); P(f, i ? b : a, 'o'); }); if (guides) for (const [ya, yb] of guides) Ln(s, 60, ya, 158, yb, 'oc t1 dsh'); };
    two(panel(g, 'At the meteor.', 'The same wave, at the same stars.'), 'Two frames with the same wave at the same stars', wave(0, 9), wave(0, 9), [[47.5, 47.5], [94.7, 94.7], [142, 142]]);
    two(panel(g, 'A layer in the air.', 'The same wave, shifted against the stars.'), 'Two frames with the same wave, shifted along the streak', wave(0, 9), wave(1.9, 9), [[47.5, 40.4], [94.7, 87.6], [142, 134.8]]);
    two(panel(g, 'At the camera.', 'A wave in one picture only, or a different one in each.'), 'A wavy streak in one frame and a straight one in the other', wave(0, 9), wave(0, 0));
    two(panel(g, 'Turbulence.', 'Each camera gets its own irregular line.'), 'Two frames with different irregular streaks', wave(.4, 3.4, 1), wave(3.1, 3.4, 1)); }

  if (PH) $('#il-suspects').before(H('p', 'swipe', null, 'Swipe the chart sideways to see the rest.'));
}
