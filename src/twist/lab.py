"""TwistLab core: a scenario (air + meteor + camera) in, a measured and rendered streak out."""
import os, json, copy, numpy as np
from scipy.ndimage import gaussian_filter
from . import ARCSEC, ground as gr, coherent as co, raytrace as rt, aoa, wiggle as wg
from .atmosphere import standard_atmosphere
from .camera import render

DEFAULT = {
    "meteor": {"speed_kms": 35.0, "height_km": 92.0, "path_km": 25.0, "elev_deg": 9.0, "pa_deg": 180.0, "xi_deg": 70.0},      # pa: direction on the sky, 180 = falling, 90 = to the right; xi: angle between view and flight
    "camera": {"f_mm": 85.0, "N": 1.2, "pitch_um": 6.95, "psf_px": 1.0, "height_m": 1.6},
    "ground": {"H": -20.0, "U10": 3.0, "z0": 0.03, "T": 268.0, "zi": 1000.0}, "free_seeing": 1.0, "wind_dir": 90.0,             # direction the wind blows to, from the view azimuth
    "solids": [], "seed": 1}
LABDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "lab", "results")


def billow(dT=6.0, thick=3.0, zi=100.0, psi_deg=75.0, stage=52, drift=1.0, shift=0.0, smooth=2.0, step=1.0):
    """Billows from the flow solver, rescaled: inversion dT [K] over `thick` [m], centre zi [m] above ground, wavelength 7 x thick,
    psi angle between the wave direction and the view, stage 38 / 44 (young), 52 (rolling up), 62 (breaking)."""
    d = np.load(os.path.join(LABDIR, "billow2d.npz")); s = thick / float(d["thick"]); h = d["h"]; F = gaussian_filter(d[f"th{stage}"], (smooth, 0, smooth), mode=("wrap", "wrap", "nearest"))[:, :, 48:208]
    return co.GridField(F, h[0] * s, h[1] * s, h[2] * s, z0=zi - 7.5 * s, psi_deg=psi_deg, U=drift, scale=dT / float(d["dT"]), step=float(h[2]) * s * step, shift=(shift, 0.0))


STAGES3D = (44, 52, 62, 75, 90, 105, 120, 140); _FIELDS = {}


def billow3d(dT=6.0, thick=3.0, zi=100.0, psi_deg=75.0, stage=75, drift=1.0, shift=(0.0, 0.0), smooth=1.0, step=1.0, site_alt=600.0):
    """Billows of a quiet night computed in three dimensions (lab/run_billow3d.py quiet), rescaled like `billow`: inversion dT [K] over `thick` [m],
    centre zi [m] above ground, first wavelength 7 x thick. stage = seconds after the start for the 3 m layer of the run:
    44-62 rolling up, 75 fully rolled, from 90 on the cores are mixed and the wave lives on at the edges of the mixed layer with its spacing unchanged,
    105-140 slowly breaking up along the crests.
    The bending strength follows pressure and temperature at the layer's own height (standard atmosphere above a site at site_alt)."""
    if stage not in _FIELDS:
        d = np.load(os.path.join(LABDIR, "billow3d_quiet.npz")); _FIELDS[stage] = (co.GridField.index_gradients(gaussian_filter(d[f"th{stage}"], smooth, mode=("wrap", "wrap", "nearest"))), d["h"], float(d["thick"]), float(d["dT"]), float(d["Lz"]))
    pre, h, th0, dT0, Lz = _FIELDS[stage]; s = thick / th0; T0, P0 = standard_atmosphere(site_alt); T1, P1 = standard_atmosphere(site_alt + zi)
    return co.GridField(None, h[0] * s, h[1] * s, h[2] * s, pre=pre, z0=zi - Lz / 2 * s, psi_deg=psi_deg, U=drift, scale=dT / dT0, step=float(h[2]) * s * step, shift=tuple(shift), P=930.0 * float(P1[0] / P0[0]), T=268.0 * float(T1[0] / T0[0]))


def plumes(psi_deg=0.0, shift=(0.0, 0.0), strength=1.0):
    """Warm plumes over a 300 W/m2 surface from the flow solver (strength scales the temperature)."""
    d = np.load(os.path.join(LABDIR, "plumes3d.npz")); h = d["h"]; return co.GridField(d["theta"], *h, z0=h[2] / 2, psi_deg=psi_deg, U=float(d["U"]), T=float(d["T0"]), scale=strength, step=float(h[2]) * 0.8, shift=tuple(shift))


SOLIDS = {"wave": co.WavyInversion, "street": co.VortexStreet, "billow": billow, "billow3d": billow3d, "plumes": plumes}
CHIRPS = [0.0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45]      # waves may bunch towards one end of the streak (level layer seen by a falling meteor)


def merged(sc):
    d = copy.deepcopy(DEFAULT)
    for k, v in sc.items():
        if isinstance(v, dict) and k in d: d[k].update(v)
        else: d[k] = v
    return d


class Kinematics:
    def __init__(self, m):
        self.e = m["elev_deg"]; self.R = float(gr.slant(m["height_km"] * 1e3, self.e)); s = np.sin(np.radians(m["xi_deg"])); self.omega = m["speed_kms"] * 1e3 * s / self.R; self.L = m["path_km"] * 1e3 * s / self.R; self.T = self.L / self.omega; a = np.radians(m["pa_deg"]); self.u = np.array([np.sin(a), np.cos(a)]); self.n = np.array([-self.u[1], self.u[0]])

    def path(self, nt):
        t = np.linspace(0, self.T, nt); return t, (self.omega * t - self.L / 2)[:, None] * self.u


def build(sc):
    m, c, g = sc["meteor"], sc["camera"], sc["ground"]; k = Kinematics(m); D = c["f_mm"] / c["N"] / 1e3; sf = gr.Surface(**g); col = gr.AirColumn(sf, m["elev_deg"], c["height_m"], sc["free_seeing"], wdir_rel=sc["wind_dir"]); solids = []
    for s in sc["solids"]:
        if isinstance(s, dict): q = dict(s); solids.append(SOLIDS[q.pop("type")](**q))
        else: solids.append(s)
    return k, D, sf, col, solids


VISIBLE_PX, VISIBLE_FWHM, OBVIOUS_PX = 0.7, 0.3, 2.0      # calibrated on the photographs: C (noticed unaided) swings 0.71 px peak to peak, D ("nearly undetectable") 0.39 px, A 2.3 px, B 3.2 px


def measure(s_as, off_as, scale, fwhm_as=None):
    """Amplitude, period and regularity of a sideways offset series.
    regular = one wave explains at least half of the motion and there are at least 3 waves (the four photographs score R2 0.58-0.83, 7-13 waves;
              random turbulence passes in under 1 % of cases).
    twist   = regular and large enough to be noticed: peak to peak at least 0.7 px and 0.3 of the streak width (photograph C is the smallest noticed).
    obvious = twist with at least 2 px peak to peak (photographs A and B).
    The wave may bunch towards one end (CHIRPS): without that freedom no level layer could ever pass in the geometry of photographs A and B."""
    r = wg.analyse(s_as, off_as, 4 * scale, nper="fine", chirp=CHIRPS); pp = 2 * r["amp"]; c = r["cycles"]; reg = (r["R2"] >= 0.5) & (c >= 3); ok = reg & (pp >= VISIBLE_PX * scale)
    if fwhm_as is not None: ok &= pp >= VISIBLE_FWHM * fwhm_as
    return dict(rms=r["rms"], pp=pp, period_deg=r["period"] / 3600, R2=r["R2"], cycles=c, chirp=r["chirp"], half_range=np.ptp(r["resid"], axis=1) / 2, regular=reg, twist=ok, obvious=ok & (pp >= OBVIOUS_PX * scale))


def run(sc, nt=900, npupil=0, star_s=0.0, turbulence=True, iters=12, lens_rays=7, tol=1e-7):
    """Ray-trace one streak. npupil > 0 also traces the pupil for the blur; star_s > 0 also a star exposed that long."""
    sc = merged(sc); k, D, sf, col, solids = build(sc); rng = np.random.default_rng(sc["seed"]); c = sc["camera"]; scale = c["pitch_um"] / (c["f_mm"] * 1e3) * ARCSEC; st = rng.bit_generator.state
    tb = rt.Turbulence(col, D, rng) if turbulence else None; t, src = k.path(nt); cen = rt.pupil(D, lens_rays) if solids else np.zeros((1, 2)); img, _, resid = rt.trace(src, t, sc["meteor"]["elev_deg"], tb, solids, cen, c["height_m"], iters, True, tol, k.R); img = img.mean(1); d = (img - src) * ARCSEC
    s = (src @ k.u + k.L / 2) * ARCSEC; along, across = d @ k.u, d @ k.n; dt = t[1] - t[0]; _, obs = wg.observed_series(across, dt, k.omega * ARCSEC, c["psf_px"] * scale, max(scale, k.L * ARCSEC / 600)); so = np.linspace(0, s[-1], obs.shape[1], endpoint=False) if False else np.arange(obs.shape[1]) * max(scale, k.L * ARCSEC / 600)
    out = dict(t=t, s=s, img=img, along=along, across=across, s_obs=so, obs=wg.detrend(so, obs)[0], scale=scale, D=D, omega=k.omega, L=k.L, T=k.T, R=k.R, seeing_zenith=col.seeing_zenith(), seeing_los=col.seeing_los(), sc=sc, kin=k, col=col, surface=sf,
               residual_as=float(resid * ARCSEC), fold=bool(np.any(np.diff(img @ k.u) < 0)))      # residual: how far the last pass of the image solve still moved; fold: the image runs backwards somewhere = several images of one point (caustic)
    lens = np.hypot(c["psf_px"] * scale * 2.355, dispersion(sc["meteor"]["elev_deg"], sc["meteor"]["pa_deg"])); fw = lens      # line width: lens and pixels, plus the colours drawn apart near the horizon
    if npupil:
        rng.bit_generator.state = st; tp = rt.Turbulence(col, D, rng, centroid=False) if turbulence else None; j = np.linspace(0, nt - 1, 24).astype(int); im = rt.trace(src[j], t[j], sc["meteor"]["elev_deg"], tp, solids, rt.pupil(D, npupil), c["height_m"], min(iters, 4)); sp = ((im - im.mean(1, keepdims=True)) @ k.n) * ARCSEC; b = 2.355 * np.sqrt((sp ** 2).mean()); fw = np.hypot(lens, b); out["blur_as"] = float(b)
    out["fwhm_as"] = float(fw); m = measure(so, obs, scale, fw); out["m"] = {q: (bool(v[0]) if q in ("twist", "regular", "obvious") else float(v[0])) for q, v in m.items()}; out["m"]["clean"] = (not out["fold"]) and out["residual_as"] < 1.0
    if star_s: ts = np.linspace(0, star_s, 400); a = rt.trace(np.zeros((400, 2)), ts, sc["meteor"]["elev_deg"], tb, solids, cen, c["height_m"], iters).mean(1) * ARCSEC; out["star"] = a - a.mean(0); out["star_t"] = ts
    return out


def dispersion(elev_deg, pa_deg=90.0):
    """Width [arcsec] by which the colours of a white light are drawn apart across a streak near the horizon: 1.3 % of the refraction
    (Bennett's formula; the 450-650 nm band spans 1.9 %, equal to a Gaussian of 1.3 % full width at half maximum), acting up and down,
    so in full on a sideways streak and not at all on a falling one."""
    e = max(float(elev_deg), 0.5); return 0.013 * 60.0 / np.tan(np.radians(e + 7.31 / (e + 4.4))) * abs(np.sin(np.radians(pa_deg)))


LENSES = {"24 mm": (24.0, 2.8, 6.55), "85 mm": (85.0, 1.2, 6.95), "200 mm": (200.0, 2.8, 4.3)}      # focal length, f-number, pixel pitch [um]


def remeasure(o, f_mm, N, pitch_um, psf_px=1.0, turbulence=False, seed=0, nlayers=30):
    """The same ray-traced streak as another lens and sensor would record it. turbulence=True adds the image motion of turbulent air for THAT lens
    (its own aperture), by spectral synthesis at a time step finer than the line width: use it on a streak traced with turbulence=False."""
    sc = o["sc"]; m = sc["meteor"]; scale = pitch_um / (f_mm * 1e3) * ARCSEC; psf = psf_px * scale; om = o["omega"] * ARCSEC; dt = min(0.25 * psf / om, o["T"] / 300); nt = int(round(o["T"] / dt)); tf = np.arange(nt) * dt; y = np.interp(tf, o["t"], o["across"])
    if turbulence:
        col = gr.AirColumn(o["surface"], m["elev_deg"], sc["camera"]["height_m"], sc["free_seeing"], wdir_rel=sc["wind_dir"], n=nlayers); y = y + aoa.realise(col, f_mm / N / 1e3, m["elev_deg"], o["omega"], o["T"], dt, np.random.default_rng(seed), motion_pa_deg=m["pa_deg"], n=1)[1][0][:nt] * (1 - 0.04)      # 4 % less: the light is not at infinity (most of the motion arises 10-30 km along the path of a meteor 300-900 km away)
    s, obs = wg.observed_series(y, dt, om, psf, max(scale, o["L"] * ARCSEC / 2000)); r = measure(s, wg.detrend(s, obs)[0], scale, np.hypot(2.355 * psf, dispersion(m["elev_deg"], m["pa_deg"])))
    return {q: (bool(v[0]) if q in ("twist", "regular", "obvious") else float(v[0])) for q, v in r.items()}


def picture(o, half_px=14, flux=None, sky=0.12, noise=0.03, seed=0, maxlen=1400):
    """Render the streak as the sensor records it, along the flight direction."""
    c, sc = o["scale"], o["sc"]; n = int(min(o["L"] * ARCSEC / c, maxlen)); psf = o["fwhm_as"] / 2.355 / c; t = np.linspace(0, 1, len(o["t"])); fl = np.sin(np.pi * np.clip(t, 0, 1)) ** 0.6 if flux is None else flux; x = (o["s"] + o["along"]) / c; y = half_px + (o["across"] - np.median(o["across"])) / c; f = np.linspace(0, len(t) - 1, max(4 * n, len(t))); ip = lambda a: np.interp(f, np.arange(len(t)), a)
    im = render(ip(x), ip(y), ip(fl), (2 * half_px + 1, n), max(psf, 0.5), 3); im /= np.percentile(im.max(0), 90) + 1e-30; rng = np.random.default_rng(seed); return np.clip(sky + 0.85 * im + rng.normal(0, noise, im.shape), 0, 1)


def turbulence_stats(sc, n=200, seed=1):
    """Many random streaks by exact spectral synthesis (no solids): fast statistics for parameter sweeps."""
    sc = merged(sc); k, D, sf, col, _ = build(sc); c = sc["camera"]; scale = c["pitch_um"] / (c["f_mm"] * 1e3) * ARCSEC; psf = c["psf_px"] * scale; om = k.omega * ARCSEC; dt = min(0.25 * psf / om, k.T / 200); _, ac = aoa.realise(col, D, sc["meteor"]["elev_deg"], k.omega, k.T, dt, np.random.default_rng(seed), motion_pa_deg=sc["meteor"]["pa_deg"], view_az_deg=0.0, n=n)
    s, y = wg.observed_series(ac, dt, om, psf, max(scale, k.L * ARCSEC / 400)); fw = np.sqrt((2.355 * psf) ** 2 + (col.seeing_los() * 0.8) ** 2 + dispersion(sc["meteor"]["elev_deg"], sc["meteor"]["pa_deg"]) ** 2); m = measure(s, y, scale, fw); return dict(m, scale=scale, fwhm=fw, seeing_zenith=col.seeing_zenith(), seeing_los=col.seeing_los(), omega=k.omega, L=k.L, T=k.T)
