#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Global (single-frequency) off-resonance demodulation for spiral recon.

The demodulation frequency is found on the M0 image by a coarse-to-fine sweep that
maximises image sharpness, then applied to every offset. Same convention as the
off-resonance sweep script:
    ksp_demod = ksp * exp(-2j pi df t),  t = time since the start of each readout
"""

import numpy as np
from scipy.ndimage import binary_opening, binary_fill_holes, binary_dilation


def readout_times(t_adc, n_adc, n_trs):
    """Time since the start of each readout, shape (n_trs, n_adc) [s]."""
    t = np.asarray(t_adc, dtype=float)[:n_adc * n_trs].reshape(n_trs, n_adc)
    return t - t[:, :1]


def demod(ksp, df, t_ro):
    """ksp: [samples, TRs, coils]; t_ro: (TRs, samples)."""
    return ksp if df == 0 else ksp * np.exp(-2j * np.pi * df * t_ro).T[:, :, None]


def otsu_threshold(x, nbins=256):
    x = np.asarray(x, dtype=float).ravel()
    hist, edges = np.histogram(x, bins=nbins)
    c = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * c)
    mu0 = m / np.maximum(w0, 1)
    mu1 = (m[-1] - m) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)])


def object_mask(img, dilate_px=3):
    """Otsu mask of the object, holes filled, dilated so the (blurred) edges are included."""
    a = np.abs(img)
    m = binary_fill_holes(binary_opening(a > otsu_threshold(a), iterations=1))
    return binary_dilation(m, iterations=dilate_px) if dilate_px > 0 else m


def sharpness(img, mask):
    """Normalised gradient energy inside mask; off-resonance blur in spirals lowers it."""
    a = np.abs(img)
    gy, gx = np.gradient(a)
    return float(np.sum((gx ** 2 + gy ** 2)[mask]) / (np.sum(a[mask] ** 2) + 1e-12))


def sweep(ksp, t_ro, recon_fn, freqs, mask):
    """Recon at each frequency; returns (images, sharpness)."""
    imgs = np.array([np.abs(recon_fn(demod(ksp, f, t_ro))) for f in freqs])
    return imgs, np.array([sharpness(im, mask) for im in imgs])


def find_best_df(ksp, t_ro, recon_fn, coarse_range=(-200, 200), coarse_step=10.0,
                 fine_halfwidth=12.0, fine_step=1.0, mask=None):
    """
    Coarse sweep over coarse_range, then a fine sweep +/- fine_halfwidth around the coarse peak.
    Returns dict with the best frequency (parabolic refinement of the fine peak) and both sweeps.
    """
    if mask is None:
        mask = object_mask(np.abs(recon_fn(ksp)))
    fc = np.arange(coarse_range[0], coarse_range[1] + coarse_step / 2, coarse_step)
    ic, sc = sweep(ksp, t_ro, recon_fn, fc, mask)
    f0 = fc[np.argmax(sc)]
    ff = np.arange(f0 - fine_halfwidth, f0 + fine_halfwidth + fine_step / 2, fine_step)
    imf, sf = sweep(ksp, t_ro, recon_fn, ff, mask)
    k = int(np.argmax(sf))
    best = float(ff[k])
    if 0 < k < len(ff) - 1:                       # parabolic peak refinement
        y0, y1, y2 = sf[k - 1], sf[k], sf[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            best += 0.5 * (y0 - y2) / den * fine_step
    edge = f0 in (fc[0], fc[-1])
    return dict(best_hz=best, coarse_hz=fc, coarse_sharp=sc, coarse_imgs=ic,
                fine_hz=ff, fine_sharp=sf, fine_imgs=imf, mask=mask, at_edge=edge)
