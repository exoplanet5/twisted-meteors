"""A refractive displacement cannot be silent. Air deflects light by alpha = grad(W), W = optical path error of a thin layer at distance d.
A point source at infinity is then moved AND magnified: flux = 1 + div(alpha) in angular coordinates; a streak smears it by the
image speed 1 + d(alpha_along)/d(along), so its brightness per unit length is 1 + d(alpha_across)/d(across).
For a plane wave whose wave vector makes angle b with the streak, transverse amplitude A and period p along the streak:
    brightness modulation per unit length  m = 2 pi A tan(b) / p,     deflection along the streak = A / tan(b).
So a small measured m forces a much larger deflection along the streak. Checked by exact ray tracing below."""
import json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ray_trace(A, p, b_deg, n=20001, eps=1e-3):
    """Exact inverse mapping for a plane refractive wave (arcsec). Returns amplitudes of offset and of brightness per unit length."""
    b = np.radians(b_deg); a0 = A / np.sin(b); K = 2 * np.pi / (p * np.cos(b))          # wavelength = p cos(b)
    kv = K * np.array([np.cos(b), np.sin(b)])
    f = lambda u, v: a0 * np.sin(kv[0] * u + kv[1] * v)                     # deflection magnitude along the wave vector at image position (u, v)
    def image(sx, sy):                                                    # solve image = source + alpha(image)
        u, v = sx.copy(), sy.copy()
        for _ in range(400): q = f(u, v); u, v = sx + q * np.cos(b), sy + q * np.sin(b)
        return u, v
    s = np.linspace(0, 6 * p, n); u0, v0 = image(s, 0 * s); u1, v1 = image(s + eps, 0 * s); u2, v2 = image(s, 0 * s + eps)
    mag = ((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)) / eps ** 2; speed = np.hypot(u1 - u0, v1 - v0) / eps; B = mag / speed
    return np.ptp(v0) / 2, np.ptp(B) / 2 / B.mean()


if __name__ == "__main__":
    for A, p, b in ((3, 744, 45), (3, 744, 20), (6, 618, 45), (10, 618, 60)):
        a, m = ray_trace(A, p, b); th = 2 * np.pi * A * np.tan(np.radians(b)) / p; print(f"check: A={A} p={p} b={b}: ray-traced offset {a:.2f}, modulation {100*m:.2f}%, formula {100*th:.2f}%")
    # measured: transverse semi-amplitude, period along the streak, upper limit of the brightness modulation at the wave period (see report text)
    obs = json.load(open(R + "/sims/brightness_obs.json")); out = {}
    for k, o in obs.items():
        t45 = 2 * np.pi * o["amp"] / o["period"]; tb = o["mod_max"] / t45; b = np.degrees(np.arctan(tb)); along = o["amp"] / tb
        # isotropic wave directions: chance that the modulation stays below the limit; strong focusing when d(alpha_along)/ds approaches 1
        out[k] = dict(predicted_at_45deg=float(t45), limit=o["mod_max"], b_max_deg=float(b), chance_random_direction=float(b / 90), along_needed_as=float(along), total_needed_as=float(np.hypot(along, o["amp"])), gradient_along=float(2 * np.pi * along / o["period"]))
        q = out[k]; print(f"{k}: a refractive wave at 45 deg must modulate the brightness by {100*q['predicted_at_45deg']:.0f}%; measured at most {100*q['limit']:.0f}% -> wave within {q['b_max_deg']:.0f} deg of the streak (chance {q['chance_random_direction']:.2f}) and {q['along_needed_as']:.0f}\" of deflection along the streak, gradient {q['gradient_along']:.2f} (1 = caustics)")
    json.dump(out, open(R + "/sims/sim_J.json", "w"), indent=1)
