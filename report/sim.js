// Streak simulator core. Units: arcsec, seconds, metres. Same physics as src/twist (thin frozen layers, G-tilt, sweeping line of sight).
const TwistSim = (() => {
  let T = null;
  const init = t => { T = t; T.lx = t.x.map(Math.log); T.lG = t.G.map(Math.log); };
  const mulberry = a => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const G = x => { const l = Math.log(x), X = T.lx, n = X.length; if (l <= X[0]) return Math.exp(T.lG[0] - (l - X[0]) * 2 / 3); if (l >= X[n - 1]) return 0; let i = Math.min(n - 2, Math.floor((l - X[0]) / (X[1] - X[0]))); const w = (l - X[i]) / (X[i + 1] - X[i]); return Math.exp(T.lG[i] * (1 - w) + T.lG[i + 1] * w); };
  const AS = 206264.806;
  // two-sided temporal density of across-track image motion [arcsec^2/Hz]
  const psd = (f, p) => { const s = Math.sin(p.elev * Math.PI / 180), J = T.J1 * Math.pow(p.seeing, 5 / 3) / s, k0 = T.a * 2 * Math.PI / 25; let S = 0;
    for (let i = 0; i < T.h.length; i++) { const d = T.h[i] / s, wind = 5 + 45 * Math.exp(-(((T.h[i] - 9400) / 4800) ** 2)), v = Math.hypot(d * p.omega / AS, wind), k = 2 * Math.PI * f / v; S += T.w[i] * J * Math.pow(p.D, 2 / 3) * G(Math.hypot(k, k0) * p.D) * 2 * Math.PI / v; }
    return S * AS * AS; };
  // displacement across the track at n times spanning T0 seconds
  const atmosphere = (p, n, T0, seed) => { const r = mulberry(seed), out = new Float64Array(n), M = 260, f0 = 0.15 / T0, f1 = Math.min(0.45 * n / T0, 4000), q = Math.log(f1 / f0) / M;
    for (let m = 0; m < M; m++) { const f = f0 * Math.exp(q * (m + r())), a = Math.sqrt(4 * psd(f, p) * f * q) * Math.sqrt(-Math.log(1 - r())), ph = 2 * Math.PI * r(), w = 2 * Math.PI * f * T0 / (n - 1); for (let i = 0; i < n; i++) out[i] += a * Math.cos(w * i + ph); }
    return out; };
  const shake = (p, n, T0) => { const out = new Float64Array(n), w = 2 * Math.PI * p.shakeF; for (let i = 0; i < n; i++) { const t = i * T0 / (n - 1); out[i] = p.shakeA * Math.sin(w * t + 0.6) * (p.decay > 0 ? Math.exp(-t / p.decay) : 1); } return out; };
  const smooth = (y, sig) => { if (sig < 0.3) return Float64Array.from(y); const h = Math.ceil(3.5 * sig), n = y.length, o = new Float64Array(n), g = []; let s = 0; for (let j = -h; j <= h; j++) { g.push(Math.exp(-0.5 * (j / sig) ** 2)); s += g[g.length - 1]; } for (let i = 0; i < n; i++) { let v = 0; for (let j = -h; j <= h; j++) v += g[j + h] * y[Math.min(n - 1, Math.max(0, i + j))]; o[i] = v / s; } return o; };
  const rms = y => { const n = y.length; let S = [0, 0, 0, 0, 0], B = [0, 0, 0]; for (let i = 0; i < n; i++) { const u = 2 * i / (n - 1) - 1; let q = 1; for (let k = 0; k < 5; k++) { S[k] += q; if (k < 3) B[k] += q * y[i]; q *= u; } }
    const M = [[S[0], S[1], S[2], B[0]], [S[1], S[2], S[3], B[1]], [S[2], S[3], S[4], B[2]]]; for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k]; } const c = [0, 1, 2].map(i => M[i][3] / M[i][i]); let v = 0; const o = new Float64Array(n); for (let i = 0; i < n; i++) { const u = 2 * i / (n - 1) - 1; o[i] = y[i] - c[0] - c[1] * u - c[2] * u * u; v += o[i] * o[i]; } return { rms: Math.sqrt(v / n), resid: o }; };
  return { init, atmosphere, shake, smooth, rms, psd, mulberry };
})();
if (typeof module !== 'undefined') module.exports = TwistSim;
