"""Three-dimensional ray tracing from a camera to a moving light source.

Rays start at points of the lens pupil in an image direction and are followed OUT through the air: d(alpha)/ds = grad_perp(n), d(offset)/ds = alpha.
The source direction is image direction + total bending, so the image position of a source is found by iterating image = source - bending(image);
bending is evaluated on the bent path (not on a straight line), which matters near the horizon and for strong structures.

Air = (a) turbulence, as thin slabs of random Fourier modes: any scale from millimetres to tens of metres without a grid, non-periodic, exact gradients.
Each mode is carried by the wind and loses its phase at the eddy rate k^(2/3) eps^(1/3); (b) solid structures (coherent.py), integrated step by step.
Axes: x horizontal along the view, y to the right, z up from the ground. Image angles (right, up) in rad about the reference direction.
"""
import numpy as np, torch
from scipy.special import j1

torch.set_num_threads(4); DT = torch.float64


class Turbulence:
    def __init__(self, column, D, rng, nk=46, na=9, lam=550e-9, centroid=True, kmax_D=None):
        """centroid=True: bending averaged over the pupil (for wiggles); False: local slope, for tracing many pupil points (for blur)."""
        c = column; self.c = c; n = len(c.z); kopt = 2 * np.pi / lam; K, A, B, PH, NU = [], [], [], [], []
        for i in range(n):
            k0 = 2 * np.pi / c.L0[i]; hi = min(6.0 / c.l0[i], (kmax_D or (10.0 if centroid else 40.0)) / D); lo = min(k0 / 8, hi / 50); e = np.geomspace(lo, hi, nk + 1); k = np.sqrt(e[1:] * e[:-1]); dA = np.pi * (e[1:] ** 2 - e[:-1] ** 2) / na
            th = (np.arange(na)[None] + rng.random((nk, 1)) + 0.7 * (rng.random((nk, na)) - 0.5)) * 2 * np.pi / na; kk = np.repeat(k[:, None], na, 1) * np.exp((rng.random((nk, na)) - 0.5) * np.log(e[1] / e[0]))
            S = 2 * np.pi * 0.033 * c.J[i] * (k ** 2 + k0 ** 2) ** (-11 / 6) * np.exp(-(k * c.l0[i] / 5.92) ** 2) * np.cos(np.minimum(k ** 2 * c.d[i] / (2 * kopt), 1e4)) ** 2
            if centroid: x = np.maximum(k * D / 2, 1e-9); S = S * (2 * j1(x) / x) ** 2
            s = np.sqrt(S * dA)[:, None]; K.append(np.stack([kk * np.cos(th), kk * np.sin(th)], -1).reshape(-1, 2)); A.append((s * rng.standard_normal((nk, na))).ravel()); B.append((s * rng.standard_normal((nk, na))).ravel()); NU.append((rng.standard_normal((nk, na)) * k[:, None] ** (2 / 3) * c.eps[i] ** (1 / 3)).ravel())
        f = lambda a: torch.tensor(np.array(a), dtype=DT); self.K, self.A, self.B, self.NU = f(K), f(A), f(B), f(NU); self.d = c.d; self.centroid = centroid
        w = np.radians(c.wdir_rel); se = np.sin(np.radians(c.elev)); self.V = np.stack([c.wind * np.sin(w), -c.wind * np.cos(w) * se], -1)      # wind in the plane of the sky (right, up); wdir_rel = direction it blows TO, from the view azimuth

    def bend(self, i, u, t):
        """Bending (right, up) by slab i at transverse positions u (R,2) and times t (R,)."""
        ph = u @ self.K[i].T - torch.outer(t, self.K[i] @ torch.tensor(self.V[i], dtype=DT) - self.NU[i]); g = -self.A[i] * torch.sin(ph) + self.B[i] * torch.cos(ph); return g @ self.K[i]


def pupil(D, n=1):
    if n == 1: return np.zeros((1, 2))
    i = np.arange(n) + 0.5; r = D / 2 * np.sqrt(i / n); a = np.pi * (1 + 5 ** 0.5) * i; return np.stack([r * np.cos(a), r * np.sin(a)], -1)


R_EARTH = 6.371e6


def trace(src, t, elev_deg, turb=None, solids=(), pup=np.zeros((1, 2)), cam_height=1.6, iters=12, return_parts=False, tol=1e-7, source_range=None, chunk=16):
    """src (N,2): source direction (right, up) [rad] about the reference direction at elevation elev_deg; t (N,) [s].
    Returns image directions (N, P, 2) [rad]; with return_parts also the bending by each solid and by turbulence, and the last change of the image [rad].
    Solids: the image is found by repeating image = source - bending(image) until it moves by less than tol (0.02 arcsec) or `iters` passes are
    used; iters=1 is one straight pass (enough for weak fields). Steps are shortened while the passes stall (strong bending near a caustic).
    Turbulence is added in ONE pass along the path found for the solids. Repeating the image solve through turbulence does not converge near the
    horizon: distant slabs change faster with direction than the solve can follow (strong-scintillation regime), and the theory of image
    motion is first order anyway. For turbulence made with centroid=True the bending is taken at the centre of the lens, because the lens
    average is already in it.
    Horizontal layers lie on a round Earth: a ray of elevation e meets height h at s = -R sin e + sqrt(R^2 sin^2 e + 2 R h + h^2), and more steeply
    than it left the camera. source_range [m]: distance of the light. Bending at distance s then shifts the image by bending x (1 - s / range).
    Solids are integrated `chunk` steps at a time: within a chunk the ray keeps the direction it had on entering it (a few metres of path), which
    changes the image by 0.002 arcsec in the strongest case tried (against chunk=1) and makes the tracer about four times faster."""
    N, P = len(src), len(pup); S = torch.tensor(np.repeat(np.asarray(src, float)[:, None], P, 1).reshape(-1, 2), dtype=DT); T = torch.tensor(np.repeat(np.asarray(t, float), P), dtype=DT); p = torch.tensor(np.tile(pup, (N, 1)), dtype=DT); img = S.clone(); e0 = np.radians(elev_deg); Rc = R_EARTH + cam_height
    tev = [(d, "t", i) for i, d in enumerate(turb.d)] if turb is not None else []; sev = []; centre = p if (turb is not None and getattr(turb, "centroid", False)) else 0.0
    for q, so in enumerate(solids): sev += [(a, "s", (b, q)) for a, b in so.segments(e0, cam_height)]
    key = lambda x: x[0]; sev.sort(key=key); every = sorted(tev + sev, key=key)

    def one_pass(img, todo):
        el, az = e0 + img[:, 1], img[:, 0] / np.cos(e0); ce, sel = torch.cos(el), torch.sin(el); dirv = torch.stack([ce * torch.cos(az), ce * torch.sin(az), sel], -1); right = torch.stack([-torch.sin(az), torch.cos(az), 0 * az], -1); up = torch.stack([-sel * torch.cos(az), -sel * torch.sin(az), ce], -1)
        alpha = torch.zeros_like(img); shift = torch.zeros_like(img); off = p.clone(); s_now = torch.zeros(N * P, 1, dtype=DT); rs = (Rc * sel)[:, None]; parts = {"turbulence": torch.zeros_like(img)}
        along = lambda dist: (lambda h: (2 * Rc * h + h * h) / (rs + torch.sqrt(rs ** 2 + 2 * Rc * h + h * h)))(dist * np.sin(e0))      # level reached at `dist` on the flat reference ray -> distance along THIS ray on a round Earth
        far = (lambda s_: 1.0) if source_range is None else (lambda s_: 1.0 - s_ / source_range)                                           # the light is not at infinity
        i, n_ev = 0, len(todo)
        while i < n_ev:
            d, kind, arg = todo[i]
            if kind == "t":
                off_d = off + alpha * (d - s_now); g = turb.bend(arg, img * d + off_d - centre, T); alpha = alpha + g; w = g * far(d); shift = shift + w; off = off_d; s_now = torch.full_like(s_now, float(d)); parts["turbulence"] = parts["turbulence"] + w; i += 1; continue
            q = arg[1]; j = i
            while j < n_ev and j - i < chunk and todo[j][1] == "s" and todo[j][2][1] == q: j += 1
            K = j - i; lay = solids[q].layered; da = torch.tensor([todo[m][0] for m in range(i, j)], dtype=DT)[None]; db = torch.tensor([todo[m][2][0] for m in range(i, j)], dtype=DT)[None]
            A_, B_ = (along(da), along(db)) if lay else (da.expand(N * P, K), db.expand(N * P, K)); ds = B_ - A_; sm = A_ + ds / 2                       # (rays, steps)
            om = off[:, None, :] + alpha[:, None, :] * (sm - s_now)[:, :, None]; pos = dirv[:, None, :] * sm[:, :, None] + right[:, None, :] * om[:, :, :1] + up[:, None, :] * om[:, :, 1:]
            X, Y, Z = pos[..., 0].reshape(-1), pos[..., 1].reshape(-1), pos[..., 2].reshape(-1); drop = (X ** 2 + Y ** 2) / (2 * (Rc + Z)) if lay else 0.0; gx, gy, gz = solids[q].grad(X, Y, Z + cam_height + drop, T.repeat_interleave(K))
            if lay: gx, gy, gz = gx + gz * X / Rc, gy + gz * Y / Rc, gz - (gx * X + gy * Y) / Rc      # the layer's own vertical leans by distance / R against the camera's
            gx, gy, gz = gx.reshape(-1, K), gy.reshape(-1, K), gz.reshape(-1, K); G = torch.stack([gx * right[:, None, 0] + gy * right[:, None, 1], gx * up[:, None, 0] + gy * up[:, None, 1] + gz * up[:, None, 2]], -1) * ds[:, :, None]
            end = B_[:, -1:]; off = off + alpha * (end - s_now) + (G * (end - sm)[:, :, None]).sum(1); alpha = alpha + G.sum(1); w = (G * far(sm)[:, :, None]).sum(1) if source_range is not None else G.sum(1); shift = shift + w; s_now = end; parts[f"solid{q}"] = parts.get(f"solid{q}", 0) + w; i = j
        return shift, parts

    prev, change, relax, passes = np.inf, 0.0, 1.0, 0
    for it in range(iters if (sev and iters > 1) else 0):                         # image solve through the solids alone
        step = S - one_pass(img, sev)[0] - img; change = step.abs().max().item(); passes += 1
        if change < tol: img = img + step; break
        relax = max(0.5 * relax, 0.15) if change > 0.9 * prev else min(1.0, 1.3 * relax)      # shorter steps while the solve stalls or grows (strong bending near a caustic), full steps again once it converges
        img = img + relax * step; prev = change
    trace.passes = passes
    parts = {"turbulence": torch.zeros_like(img)}
    if every: shift, parts = one_pass(img, every); img = S - shift               # everything once, along that path
    out = img.reshape(N, P, 2).numpy(); return (out, {k: v.reshape(N, P, 2).numpy() for k, v in parts.items()}, change) if return_parts else out
