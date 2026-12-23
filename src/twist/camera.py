"""Image formation: a moving point source, displaced by atmosphere and camera, integrated on a pixel grid."""
import numpy as np
from scipy import ndimage as ndi
from . import ARCSEC


class Camera:
    def __init__(self, f_mm, N, pitch_um, psf_px=0.9, name=""):
        self.f_mm, self.N, self.pitch_um, self.psf_px, self.name = f_mm, N, pitch_um, psf_px, name

    @property
    def D(self): return self.f_mm / self.N / 1000.0

    @property
    def scale(self): return self.pitch_um / (self.f_mm * 1000.0) * ARCSEC


CAMERAS = {
    "6D 24mm f/2.8": Camera(24, 2.8, 6.55, 0.72), "1DX 85mm f/1.2": Camera(85, 1.2, 6.95, 1.1), "135mm f/2": Camera(135, 2.0, 5.9, 0.9),
    "200mm f/2": Camera(200, 2.0, 4.3, 0.9), "400mm f/2.8": Camera(400, 2.8, 4.3, 0.9), "616mm f/2.2 scope": Camera(616, 2.2, 3.76, 1.1),
    "1000mm f/8 scope": Camera(1000, 8, 3.76, 0.9),
}


def render(x, y, w, shape, sigma_px, over=3):
    """Integrate samples (x, y in px, weight w) into an image: bilinear splat on an oversampled grid, Gaussian PSF, binning."""
    H, W = shape[0] * over, shape[1] * over; X = (np.asarray(x) + 0.5) * over - 0.5; Y = (np.asarray(y) + 0.5) * over - 0.5
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int); fx, fy = X - ix, Y - iy; w = np.broadcast_to(w, X.shape); img = np.zeros(H * W)
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            a, b = ix + dx, iy + dy; m = (a >= 0) & (a < W) & (b >= 0) & (b < H); img += np.bincount(b[m] * W + a[m], (w * wx * wy)[m], minlength=H * W)
    img = ndi.gaussian_filter(img.reshape(H, W), sigma_px * over, mode="constant"); return img.reshape(shape[0], over, shape[1], over).sum((1, 3))


def streak_image(cam, omega_as, T, along_as, across_as, dt, flux=1.0, margin=14, slope=0.02, sky=0.0, noise=0.0, rng=None):
    """Horizontal streak: speed omega_as [arcsec/s] for T s with displacements along/across [arcsec] sampled at dt.
    `slope` tilts the streak against the pixel rows, as in real frames."""
    t = np.arange(len(across_as)) * dt; k = 1 / cam.scale; L = omega_as * T * k; s = omega_as * t + along_as
    x = margin + s * k; y = margin + slope * s * k + across_as * k; shape = (int(2 * margin + abs(slope) * L + 1), int(L + 2 * margin))
    img = render(x, y, np.asarray(flux) * dt * np.ones_like(t), shape, cam.psf_px)
    img *= 1.0 / (np.median(img.max(0)[margin:-margin]) + 1e-30)
    return img + sky + (rng.normal(0, noise, shape) if noise and rng is not None else 0.0)


def star_image(cam, T, x_as, y_as, drift_as=(15.04, 0.0), size=41, dt=1e-3):
    """Star exposed for T s: diurnal drift vector [arcsec/s] plus displacement series [arcsec]."""
    n = len(x_as); t = (np.arange(n) + 0.5) * dt - T / 2; c = size // 2
    return render(c + (drift_as[0] * t + x_as) / cam.scale, c + (drift_as[1] * t + y_as) / cam.scale, np.full(n, 1.0 / n), (size, size), cam.psf_px, 5)
