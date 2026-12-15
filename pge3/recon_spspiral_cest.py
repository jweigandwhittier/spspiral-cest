"""Online reconstruction of the spiral CEST protocols for pulserver (pge3).

Deployed as recon<N>.py beside a protocol written by make_pge3_protocol.py. Each saturation
offset is one SET of the series; its image is reconstructed as soon as the offset's last
readout arrives (in a worker thread, while the next offset is acquired), and once the last
offset is in, the CEST analysis runs and is sent to the scanner database as further series.

Series sent (image_series_index):
  0  one magnitude image per offset, in acquisition order
  1  Z = S / S_ref [%], saturated offsets in ascending ppm
  2  MTRasym = Z(-X) - Z(+X) [%] for every +/-X pair the protocol plays, uncorrected
  3  B0 map [Hz], from the water dip of the Z-spectrum             (Z-spectrum protocols)
  4  B0-corrected MTRasym [%] at CestMTRasymPpm                    (Z-spectrum protocols)
  5  plot: mean Z-spectrum and MTRasym in the mask, raw and B0-corrected (secondary capture)

A Z-spectrum protocol also leaves its B0 map [Hz] in the exam (pulserver's B0_MAP), where a
later series of the exam reads it resampled onto its own grid, as recon_rnoe_mrf.py does.

S_ref is the mean of the M0 offsets (|offset| >= CestM0ThresholdPpm); on a Z-spectrum
protocol with far offsets (CestFarPpm <= |offset| < M0 threshold) it is their mean instead,
as recon_zspec_example.py's NORM_REF = 'far' does. "Z-spectrum protocol" means at least
MIN_ZSPEC_OFFSETS saturated offsets with both signs inside +/-CestB0SearchPpm.

Image reconstruction matches recon_zspec_example.py's adjoint (every TR of the offset in one
image, gridded with density compensation) but combines the coils with nonlinear-inversion
sensitivities (bart nlinv) instead of root sum of squares; maps and density are computed on
the first offset and reused for the rest (same trajectory, same coils). The trajectory is the
one pulserver writes on each readout from the .seq, golden-angle rotations included.

Tunable from the protocol, as ReconParameters definitions (make_pge3_protocol.py --recon):
  CestM0ThresholdPpm (50)  CestFarPpm (9.5)  CestB0SearchPpm (1.5)  CestMTRasymPpm (2 3.5)
  CestMaskFraction (0.08)  CestBurnInTRs (0)  CestNormRef ('auto' | 'm0' | 'far')
  Retrospective cardiac self-gating (off by default), as recon_core.py steps 3-5 do it:
  CestSelfGating (0 | 1)  CestHeartRateBpm (70, the approximate HR prior)  CestHRTolBpm (10)
  CestCardiacBins (8)  CestNavSamples (8)  CestGatedMapsBin (-1: maps from all TRs; else that bin)
  Display scaling of the magnitude images (series 0 and the cine), like Siemens' image scale
  factor: CestImageScale (0: automatic, the first offset image's 99th percentile is stored at
  CestDisplayPeak; > 0: that multiplier) and CestDisplayPeak (1000; console user23). One factor for the whole
  series, so offsets keep their ratios; the maps are computed from the unscaled images.

With CestSelfGating = 1, each offset's train is gated on its own: the coil-wise navigator (the
first CestNavSamples samples from the spiral centre), golden-angle-locked harmonics removed,
PCA, the PC scored for cardiac power and periodicity within HR +/- tolerance and accepted only
if its detected beats give an HR in that window, band-passed, and its Hilbert phase binned.
Extra series:
  6  cine: CestCardiacBins images per offset (image index = offset * bins + bin)
  7  gating QC plot per offset (filtered PC, triggers, HR)        (matplotlib only)
Bin 0 is centred on the peak of the filtered navigator PC, NOT on the R wave: which bin is
diastole has to be read off the cine. When gating fails on an offset (too few TRs, no PC in
the HR window), that offset falls back to the ungated image and the log says so.
The gating needs scipy (signal, optimize, stats) in EnvPulserver on the VRE.

NUFFTs, density and coil maps run on the GPU the proxy gives the series (context.device) and
fall back to the CPU, for the rest of the series, the first time the GPU fails.
Dependencies: numpy, torch, bartorch and pulserver (all in EnvPulserver); matplotlib only for
series 5, which is skipped without it.

@author: jonah
"""

from __future__ import annotations

import logging
import math

import numpy as np

from pulserver.mrd import AcquisitionFlag, user_parameter
from pulserver.recon import ReconPlugin, ReconResult

log = logging.getLogger("pulserver.recon.spspiral_cest")

DEFAULTS = {
    "CestM0ThresholdPpm": 50.0,
    "CestFarPpm": 9.5,
    "CestB0SearchPpm": 1.5,
    "CestMTRasymPpm": (2.0, 3.5),
    "CestMaskFraction": 0.08,
    "CestBurnInTRs": 0,
    "CestNormRef": "auto",
    "CestSelfGating": 0,
    "CestHeartRateBpm": 70.0,
    "CestHRTolBpm": 10.0,
    "CestCardiacBins": 8,
    "CestNavSamples": 8,
    "CestGatedMapsBin": -1,
    "CestImageScale": 0.0,
    "CestDisplayPeak": 1000.0,
}
MIN_ZSPEC_OFFSETS = 5          # saturated offsets inside +/- B0 search needed to fit B0
MAX_VIRTUAL_COILS = 12         # SVD coil compression above this many receive channels
GAMMA_HZ_PER_T = 42.576e6

(SERIES_OFFSETS, SERIES_Z, SERIES_MTRASYM, SERIES_B0, SERIES_MTRASYM_B0, SERIES_PLOT,
 SERIES_CINE, SERIES_GATING_PLOT) = range(8)
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
N_HARM = 6                     # golden-angle-locked harmonics removed from the navigator
N_PC_CHECK = 8
MIN_GATING_SECONDS = 4.0       # fewer seconds of steady state than this: no gating

# DICOM stores integers through one rescale per series, which pulserver otherwise takes from the
# series' first image; fixed ranges keep later images from being clipped.
#   value = stored * slope + intercept
RESCALE_PERCENT = {"RescaleSlope": 0.01, "RescaleIntercept": 0.0}          # Z: 0 .. 655 %
RESCALE_SIGNED_PERCENT = {"RescaleSlope": 0.01, "RescaleIntercept": -300.0}  # MTRasym: -300 .. 355 %
RESCALE_HZ = {"RescaleSlope": 0.1, "RescaleIntercept": -3000.0}            # B0: -3000 .. 3553 Hz


# ---------------------------------------------------------------------------------------------
# Readouts -> k-space, trajectory
# ---------------------------------------------------------------------------------------------
def stack_readouts(acquisitions):
    """(shots, coils, samples) k-space, (shots, samples, 2) trajectory [1/m], dwell [s]."""
    ksp = np.stack([np.asarray(a.data) for a in acquisitions]).astype(np.complex64)
    if acquisitions[0].trajectory_dimensions < 2:
        raise ValueError("the readouts carry no 2D trajectory: is the series enriched from its .seq?")
    traj = np.stack([np.asarray(a.traj)[:, :2] for a in acquisitions]).astype(np.float32)
    dwell = float(acquisitions[0].sample_time_us) * 1e-6
    return ksp, traj, dwell


def recon_geometry(header):
    """(ny, nx) and field of view (y, x) in m from the header's reconstruction space."""
    space = header.encoding[0].reconSpace
    nx, ny = int(space.matrixSize.x), int(space.matrixSize.y)
    fx, fy = float(space.fieldOfView_mm.x) * 1e-3, float(space.fieldOfView_mm.y) * 1e-3
    if nx <= 1 or ny <= 1:
        raise ValueError("the header states no image matrix: the .seq needs a Matrix definition "
                         "(make_pge3_protocol.py writes one)")
    return (ny, nx), (fy, fx)


def grid_points(traj, fov_yx):
    """Trajectory in grid units, (shots, samples, 3) = (kx, ky, 0), as bartorch takes it."""
    pts = np.zeros((*traj.shape[:2], 3), dtype=np.float32)
    pts[..., 0] = traj[..., 0] * fov_yx[1]
    pts[..., 1] = traj[..., 1] * fov_yx[0]
    return pts


def geometry_of(header, reference):
    """The geometry of the series' images (pulserver's ExamImage fields), from a readout, for an
    unbuffered plugin whose units hold no k-space buffer to read it from."""
    region = header.encoding[0].reconSpace
    fov, matrix = region.fieldOfView_mm, region.matrixSize
    geometry = {name: tuple(float(v) for v in getattr(reference, name))
                for name in ("position", "read_dir", "phase_dir", "slice_dir")}
    geometry["field_of_view"] = (float(fov.x), float(fov.y), float(fov.z))
    geometry["matrix_size"] = (int(matrix.x), int(matrix.y), int(matrix.z))
    return geometry


def digest(array):
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Coil compression, density, coil maps, combined image
# ---------------------------------------------------------------------------------------------
def compression_basis(ksp, n_virtual):
    """(coils, virtual) SVD basis of the k-space's coil covariance."""
    coils = ksp.shape[1]
    x = ksp.transpose(1, 0, 2).reshape(coils, -1)
    evals, evecs = np.linalg.eigh(x @ x.conj().T)
    return evecs[:, np.argsort(evals)[::-1][:n_virtual]].astype(np.complex64)


def compress(ksp, basis):
    return np.einsum("cv,scn->svn", basis.conj(), ksp).astype(np.complex64)


def _tensor(array, device):
    """NumPy array as a torch tensor on `device` (None: the host)."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(array))
    return t if device is None else t.to(device)


def density(points, shape, device=None):
    import bartorch
    p = _tensor(points[..., :2].reshape(-1, 2), device)
    return bartorch.estimate_density(p, shape).reshape(points.shape[:2]).cpu().numpy()


def coil_maps(ksp, points, shape, device=None):
    """(coils, ny, nx) sensitivities by bart nlinv, as pulserver's own NUFFT recon fits them."""
    import torch
    from pulserver.recon.handlers.pics import nlinv_estimate
    samples = _tensor(ksp.transpose(1, 0, 2), device)                              # (coils, shots, n)
    maps = nlinv_estimate(samples, _tensor(points, device), (1, *shape))
    maps = maps.cpu().numpy().reshape(ksp.shape[1], *shape)
    return maps


def combined_image(ksp, points, dcf, maps, shape, device=None):
    """Density-compensated adjoint NUFFT, coils combined with the sensitivities: (ny, nx) complex."""
    import bartorch
    import torch
    y = _tensor((ksp * dcf[:, None, :]).transpose(1, 0, 2), device)[..., None]
    coil_images = bartorch.nufft_adjoint(y, _tensor(points, device), (1, *shape)).cpu().numpy()
    coil_images = coil_images.reshape(ksp.shape[1], *shape)
    if maps is None:
        return np.sqrt(np.sum(np.abs(coil_images) ** 2, axis=0)).astype(np.complex64)
    energy = np.sum(np.abs(maps) ** 2, axis=0) + 1e-12
    return (np.sum(np.conj(maps) * coil_images, axis=0) / energy).astype(np.complex64)


# ---------------------------------------------------------------------------------------------
# Retrospective cardiac self-gating (recon_core.py steps 3-5, per offset train)
# ---------------------------------------------------------------------------------------------
def estimate_burnin(nav_mag, tol=0.02, min_burnin=5):
    """TRs until the mean navigator magnitude settles within `tol` of its exponential asymptote
    (utils/recon.py estimate_burnin); None when the fit is not physical."""
    from scipy.optimize import curve_fit
    y = nav_mag.mean(axis=1)
    n = np.arange(len(y))

    def model(n, a, tau, c):
        return c + a * np.exp(-n / tau)

    try:
        popt, _ = curve_fit(model, n, y, p0=[y[0] - y[-1], max(len(y) / 10, 5), y[-1]], maxfev=5000)
        tau = popt[1]
        if not np.isfinite(tau) or tau <= 0:
            return None
    except Exception:                                                    # noqa: BLE001
        return None
    return int(np.clip(np.ceil(tau * np.log(1 / tol)), min_burnin, len(y) // 2))


def cardiac_phase(nav, lines, fs, hr_bpm, tol_bpm):
    """Cardiac phase [rad] per TR from a (TRs, coils) navigator magnitude.

    Returns (phase, info) with info: pc (1-based), hr_bpm, n_triggers, cv, f_card, filtered PC,
    trigger indices, and whether the HR is inside the prior window.
    """
    from scipy.signal import butter, detrend, filtfilt, find_peaks, hilbert, welch
    from scipy.stats import rankdata
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    nav = detrend(nav, axis=0, type="linear")
    theta = np.mod(np.asarray(lines, float) * GOLDEN_ANGLE, 2 * np.pi)
    design = np.column_stack([np.ones_like(theta)] +
                             [f(k * theta) for k in range(1, N_HARM + 1) for f in (np.cos, np.sin)])
    coef, *_ = np.linalg.lstsq(design, nav, rcond=None)
    nav = nav - design @ coef                                            # golden-angle lock removed
    u, sv, _ = np.linalg.svd(nav - nav.mean(axis=0), full_matrices=False)
    pcs = u * sv

    band = ((hr_bpm - tol_bpm) / 60.0, (hr_bpm + tol_bpm) / 60.0)
    lag_lo = max(3, int(np.floor(fs / band[1])))
    lag_hi = int(np.ceil(fs / band[0]))
    n_check = min(N_PC_CHECK, pcs.shape[1])
    frac, ac_peak, ac_lag, ratio, f_pk = (np.zeros(n_check) for _ in range(5))
    for i in range(n_check):
        x = pcs[:, i]
        f, pxx = welch(x, fs=fs, nperseg=min(256, len(x)))
        inb = (f >= band[0]) & (f <= band[1])
        broad = (f >= 0.05) & (f <= min(3.5, fs / 2))
        if not inb.any():
            continue
        frac[i] = trapz(pxx[inb], f[inb]) / max(trapz(pxx, f), 1e-30)
        ratio[i] = pxx[inb].max() / max(pxx[broad].max(), 1e-30)
        f_pk[i] = f[inb][np.argmax(pxx[inb])]
        ac = np.correlate(x - x.mean(), x - x.mean(), mode="full")
        ac = ac[len(ac) // 2:] / max(ac[len(ac) // 2], 1e-30)
        search = ac[lag_lo:min(len(ac), lag_hi + 1)]
        if search.size:
            ac_peak[i] = search.max()
            ac_lag[i] = lag_lo + np.argmax(search)
    score = np.mean([rankdata(frac), rankdata(ac_peak), rankdata(ratio)], axis=0)
    ranked = [int(i) for i in np.argsort(-score)]
    min_distance = max(1, int(0.7 * fs / band[1]))

    def hr_ok(hr):
        return np.isfinite(hr) and abs(hr - hr_bpm) <= tol_bpm

    def gate(i):
        x = pcs[:, i]
        f_card = 0.5 * (f_pk[i] + (fs / ac_lag[i] if ac_lag[i] > 0 else f_pk[i]))
        if not np.isfinite(f_card) or f_card <= 0:
            f_card = hr_bpm / 60.0

        def filt(fc):
            bw = 0.4 * fc
            b, a = butter(4, [max(fc - bw, 0.1), min(fc + bw, 0.49 * fs)], btype="band", fs=fs)
            xf = filtfilt(b, a, x - x.mean())
            pk, _ = find_peaks(xf, distance=min_distance)
            return xf, np.angle(hilbert(xf)), pk

        xf, phase, pk = filt(f_card)
        ihr = np.diff(pk) / fs
        f_ref = 1.0 / np.median(ihr) if len(ihr) else f_card
        if abs(f_ref - f_card) / f_card > 0.15 and hr_ok(60 * f_ref):
            f_card = f_ref
            xf, phase, pk = filt(f_card)
            ihr = np.diff(pk) / fs
        hr = 60 / np.median(ihr) if len(ihr) else np.nan
        cv = float(np.std(ihr) / np.median(ihr)) if len(ihr) > 1 else np.nan
        return dict(pc=i + 1, hr_bpm=float(hr), f_card=float(f_card), n_triggers=len(pk), cv=cv,
                    filtered=xf, triggers=pk, phase=phase, in_window=bool(hr_ok(hr)))

    for i in ranked:
        result = gate(i)
        if result["in_window"]:
            return result["phase"], result
    result = gate(ranked[0])
    return result["phase"], result


def gating_plot(info, fs, title):
    """(y, x, 3) uint8 QC figure of the filtered PC and its triggers, or None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pulserver.recon import figure_rgb
    except ImportError:
        return None
    t = np.arange(len(info["filtered"])) / fs
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=100)
    ax.plot(t, info["filtered"], lw=1)
    ax.plot(t[info["triggers"]], info["filtered"][info["triggers"]], "rv", ms=5)
    ax.set_xlabel("time in steady state [s]")
    ax.set_ylabel(f"PC{info['pc']} (band-passed)")
    flag = "" if info["in_window"] else "  OUTSIDE HR WINDOW"
    ax.set_title(f"{title}: {info['hr_bpm']:.0f} bpm, {info['n_triggers']} beats, "
                 f"cv {info['cv']:.2f}{flag}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rgb = figure_rgb(fig)
    plt.close(fig)
    return rgb


# ---------------------------------------------------------------------------------------------
# CEST analysis (numpy only)
# ---------------------------------------------------------------------------------------------
def interp_rows(x_sorted, y, xq):
    """Linear interpolation of y (n_x, n_vox) at per-voxel query points xq (n_q, n_vox)."""
    idx = np.clip(np.searchsorted(x_sorted, xq) - 1, 0, len(x_sorted) - 2)
    x0, x1 = x_sorted[idx], x_sorted[idx + 1]
    w = np.clip((xq - x0) / (x1 - x0), 0.0, 1.0)
    cols = np.arange(y.shape[1])[None, :]
    return (1 - w) * y[idx, cols] + w * y[idx + 1, cols]


def water_shift_ppm(offsets, z, search_ppm):
    """Per-voxel water-dip position [ppm]: least-squares parabola through the 5 offsets around the
    smallest Z within +/- search_ppm (the WASSR idea on the CEST Z-spectrum itself)."""
    inside = np.flatnonzero(np.abs(offsets) <= search_ppm)
    o, zz = offsets[inside], z[inside]
    k = np.argmin(zz, axis=0)
    half = 2
    k = np.clip(k, half, len(o) - 1 - half) if len(o) > 2 * half else np.full_like(k, len(o) // 2)
    taps = np.arange(-half, half + 1)[:, None] + k[None, :]
    taps = np.clip(taps, 0, len(o) - 1)
    xs = o[taps] - o[k][None, :]                                     # local coordinates
    ys = np.take_along_axis(zz, taps, axis=0)
    a = np.stack([xs ** 2, xs, np.ones_like(xs)], axis=-1)            # (5, vox, 3)
    ata = np.einsum("tvi,tvj->vij", a, a)
    aty = np.einsum("tvi,tv->vi", a, ys)
    coef = np.linalg.solve(ata + 1e-9 * np.eye(3), aty[..., None])[..., 0]
    c2, c1 = coef[:, 0], coef[:, 1]
    vertex = np.where(c2 > 1e-9, -c1 / (2 * np.maximum(c2, 1e-9)), 0.0)
    vertex = np.clip(vertex, xs.min(axis=0), xs.max(axis=0))
    return np.clip(o[k] + vertex, -search_ppm, search_ppm)


def smooth(img, mask, width=3):
    """Mean filter inside the mask (normalised convolution), numpy only."""
    pad = width // 2
    w = mask.astype(float)
    num = np.pad(np.where(mask, img, 0.0), pad, mode="edge")
    den = np.pad(w, pad, mode="edge")
    acc_n = sum(num[i:i + img.shape[0], j:j + img.shape[1]] for i in range(width) for j in range(width))
    acc_d = sum(den[i:i + img.shape[0], j:j + img.shape[1]] for i in range(width) for j in range(width))
    return np.where(mask, acc_n / np.maximum(acc_d, 1e-9), np.nan)


def analyse(offsets_acq, images, params, f0_hz):
    """CEST maps from offset images (n_offsets, ny, nx, magnitude). Returns a dict."""
    m0_thr, far_ppm = params["CestM0ThresholdPpm"], params["CestFarPpm"]
    search = params["CestB0SearchPpm"]
    offsets_acq = np.asarray(offsets_acq, float)
    m0 = np.abs(offsets_acq) >= m0_thr
    sat = ~m0
    far = sat & (np.abs(offsets_acq) >= far_ppm)
    zspec_mode = (np.sum(sat & (np.abs(offsets_acq) <= search)) >= MIN_ZSPEC_OFFSETS
                  and np.any(sat & (offsets_acq < 0)) and np.any(sat & (offsets_acq > 0)))

    norm = params["CestNormRef"]
    if norm == "auto":
        norm = "far" if (zspec_mode and far.any()) else ("m0" if m0.any() else "far")
    if norm == "m0" and m0.any():
        ref = images[m0].mean(axis=0)
    elif far.any():
        ref = images[far].mean(axis=0)
        norm = "far"
    else:
        ref = images.max(axis=0)
        norm = "max"
    anat = images[m0].mean(axis=0) if m0.any() else images.max(axis=0)
    mask = anat > params["CestMaskFraction"] * np.percentile(anat, 99)

    # Saturated offsets, ascending; a repeated offset keeps its LAST acquisition (as offline)
    order = []
    for o in np.unique(offsets_acq[sat]):
        order.append(np.flatnonzero(sat & np.isclose(offsets_acq, o))[-1])
    order = np.array(order, dtype=int)
    offs = offsets_acq[order]
    z = np.where(mask, images[order] / np.maximum(ref, 1e-12), np.nan)          # (n, ny, nx)

    out = dict(norm=norm, mask=mask, offsets=offs, z=z, zspec=zspec_mode, pairs={}, pairs_b0={},
               b0_hz=None)
    for x in offs[offs > 0]:
        neg = np.flatnonzero(np.isclose(offs, -x))
        if neg.size:
            pos = np.flatnonzero(np.isclose(offs, x))[0]
            out["pairs"][float(x)] = z[neg[0]] - z[pos]

    if zspec_mode:
        zm = z[:, mask]                                                          # (n, vox)
        shift = water_shift_ppm(offs, zm, search)
        b0 = np.full(mask.shape, np.nan)
        b0[mask] = shift
        b0 = smooth(b0, mask)
        out["b0_hz"] = b0 * f0_hz * 1e-6
        shift_s = b0[mask]
        for x in params["CestMTRasymPpm"]:
            x = float(x)
            if x + np.abs(shift_s).max() > np.abs(offs).max():
                continue
            q = np.stack([-x + shift_s, x + shift_s])                            # Zc(D) = Z(D + shift)
            zc = interp_rows(offs, zm, q)
            img = np.full(mask.shape, np.nan)
            img[mask] = zc[0] - zc[1]
            out["pairs_b0"][x] = img
        # mean spectra for the plot
        grid = offs[np.abs(offs) <= np.abs(offs).max() - np.abs(shift_s).max()]
        zc_all = interp_rows(offs, zm, grid[:, None] + shift_s[None, :])
        out["mean_raw"] = np.nanmean(zm, axis=1)
        out["mean_corr"] = (grid, np.nanmean(zc_all, axis=1))
    return out


def plot_rgb(result, title):
    """(y, x, 3) uint8 figure, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pulserver.recon import figure_rgb
    except ImportError:
        log.info("matplotlib not available: no plot series")
        return None
    offs = result["offsets"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), dpi=100)
    axs[0].plot(offs, 100 * result["mean_raw"], "o-", ms=3, label="measured")
    if result.get("mean_corr") is not None:
        g, zc = result["mean_corr"]
        axs[0].plot(g, 100 * zc, "-", label="B0-corrected")
    axs[0].invert_xaxis()
    axs[0].set_xlabel("saturation offset [ppm]")
    axs[0].set_ylabel(f"Z [%] (norm: {result['norm']})")
    axs[0].legend()
    axs[0].grid(alpha=0.3)
    if result.get("mean_corr") is not None:
        g, zc = result["mean_corr"]
        pos = g[g > 0]
        asym = [np.interp(-p, g, zc) - np.interp(p, g, zc) for p in pos]
        axs[1].plot(pos, 100 * np.asarray(asym), "o-", ms=3)
        axs[1].set_xlabel("offset [ppm]")
        axs[1].set_ylabel("MTRasym [%] (B0-corrected)")
        axs[1].axhline(0, color="k", lw=0.5)
        axs[1].grid(alpha=0.3)
    else:
        axs[1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    rgb = figure_rgb(fig)
    plt.close(fig)
    return rgb


# ---------------------------------------------------------------------------------------------
# The plugin
# ---------------------------------------------------------------------------------------------
def describe(prefix, values, unit, limit=64):
    """A DICOM SeriesDescription (LO, at most 64 characters) listing values, or their range."""
    values = [float(v) for v in values]
    text = f"{prefix} {','.join(f'{v:g}' for v in values)} {unit}"
    if len(text) > limit and values:
        text = f"{prefix} {len(values)}x {min(values):g}..{max(values):g} {unit}"
    return text[:limit]


def _parameters(header):
    params = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        text = user_parameter(header, key)
        if text is None:
            continue
        if isinstance(default, tuple):
            params[key] = tuple(float(v) for v in str(text).split())
        elif isinstance(default, str):
            params[key] = str(text).strip()
        else:
            params[key] = type(default)(float(text))
    return params


class SpiralCestRecon(ReconPlugin):
    """One image per saturation offset as each closes; CEST maps after the last."""

    recon_in_worker = True

    def __init__(self):
        super().__init__(
            triggers={"imaging": AcquisitionFlag.LAST_IN_SET},
            buffered=False,
            reject_flags=AcquisitionFlag.IS_DUMMYSCAN_DATA,
        )

    def memo(self, context, key, compute, what=None):
        """context.memoized where pulserver has it (>= 0.4.6x); a per-series dict where it does
        not (0.4.22, the scanner's): computed once per series either way."""
        if hasattr(type(context), "memoized"):
            return context.memoized(key, compute, what=what)
        if key not in self._memos:
            self._memos[key] = compute()
            if what:
                log.info("%s computed and kept for the rest of the series", what)
        return self._memos[key]

    def startup(self, context):
        super().startup(context)
        self._memos = {}
        self.device = getattr(context, "device", None)      # the GPU the proxy gave, or None
        log.info("NUFFTs on %s", self.device or "the CPU")
        header = context.header
        self.params = _parameters(header)
        text = user_parameter(header, "Offsets_ppm")
        if text is None:
            raise ValueError("the series states no Offsets_ppm: build the protocol with "
                             "make_pge3_protocol.py, which lists it in ReconParameters")
        self.offsets = np.array([float(v) for v in str(text).split()])
        self.shape, self.fov = recon_geometry(header)
        field = getattr(header.acquisitionSystemInformation, "systemFieldStrength_T", None)
        self.f0_hz = GAMMA_HZ_PER_T * float(field or 3.0)
        self.images = {}
        self.cines = {}
        self.display_scale = None
        self.reference = None
        self.offsets_description = describe("CEST", self.offsets, "ppm acq order")
        self.done = False
        self.gating = bool(int(self.params["CestSelfGating"]))
        self.tr_s = None
        if self.gating:
            tr = user_parameter(header, "TR")                         # seconds, from the .seq
            if tr is None:
                seq_tr = getattr(getattr(header, "sequenceParameters", None), "TR", None)
                tr = float(seq_tr[0]) * 1e-3 if seq_tr else None           # MRD states ms
            self.tr_s = float(str(tr).split()[0]) if tr is not None else None
            if not self.tr_s or self.tr_s <= 0:
                log.warning("self-gating asked for, but the series states no TR "
                            "(add TR to ReconParameters): gating off")
                self.gating = False
            else:
                log.info("self-gating on: HR prior %.0f +/- %.0f bpm, %d bins, TR %.2f ms",
                         self.params["CestHeartRateBpm"], self.params["CestHRTolBpm"],
                         int(self.params["CestCardiacBins"]), self.tr_s * 1e3)
        log.info("spiral CEST: %d offsets %s ppm, matrix %s, B0 %.2f T",
                 len(self.offsets), np.round(self.offsets, 2).tolist(), self.shape, self.f0_hz / GAMMA_HZ_PER_T)

    def recon(self, context, branch, data):
        del branch
        acqs = data.acquisitions
        if not acqs:
            return None
        s = int(data.counters.get("set", 0))
        burn = int(self.params["CestBurnInTRs"])
        acqs = acqs[burn:] if len(acqs) > burn else acqs
        ksp, traj, _ = stack_readouts(acqs)
        points = grid_points(traj, self.fov)

        if ksp.shape[1] > MAX_VIRTUAL_COILS:
            basis = self.memo(context, ("spspiral-cest", "coil basis"),
                                     lambda: compression_basis(ksp, MAX_VIRTUAL_COILS),
                                     what="coil compression")
            ksp = compress(ksp, basis)
        dcf = self.memo(context, ("spspiral-cest", "density", digest(points)),
                               lambda: self.on_device(density, points, self.shape),
                               what="density compensation")

        def fit_maps():
            try:
                return self.on_device(coil_maps, ksp, points, self.shape)
            except Exception as error:                                   # noqa: BLE001
                log.warning("coil maps failed (%s): combining by root sum of squares", error)
                return None

        maps = self.memo(context, ("spspiral-cest", "coil maps"), fit_maps, what="coil sensitivities")
        image = np.abs(self.on_device(combined_image, ksp, points, dcf, maps, self.shape))
        self.reference = acqs[len(acqs) // 2]
        offset = self.offsets[s] if s < len(self.offsets) else float("nan")

        results = []
        if self.gating:
            results += self.gated(context, s, offset, acqs, ksp, traj, points, maps)
            maps_bin = int(self.params["CestGatedMapsBin"])
            cine = self.cines.get(s)
            if maps_bin >= 0 and cine is not None and maps_bin < len(cine):
                image = cine[maps_bin]
        self.images[s] = image
        log.info("offset %d/%d (%+.2f ppm) reconstructed", s + 1, len(self.offsets), offset)

        results.insert(0, ReconResult(self.displayed(image), reference=self.reference,
                                      series_index=SERIES_OFFSETS, image_index=s,
                                      attributes={"SeriesDescription": self.offsets_description,
                                                  **self.display_attributes()}))
        if len(self.images) == len(self.offsets) and not self.done:
            self.done = True
            results += self.cest_results(context, data)
        return results

    def on_device(self, fn, *args):
        """fn(*args, device=...) on the series' GPU; on the CPU for the rest of the series if it fails."""
        if self.device is not None:
            try:
                return fn(*args, device=self.device)
            except Exception as error:                                   # noqa: BLE001
                log.warning("GPU %s failed (%s): CPU for the rest of the series", self.device, error)
                self.device = None
        return fn(*args, device=None)

    def displayed(self, image):
        """Magnitude image in display units: one factor for the series, fixed by its first image."""
        image = np.nan_to_num(np.abs(np.asarray(image, dtype=np.float64)))
        if self.display_scale is None:
            fixed = float(self.params["CestImageScale"])
            if fixed > 0:
                self.display_scale = fixed
            else:
                p99 = float(np.percentile(image, 99))
                self.display_scale = float(self.params["CestDisplayPeak"]) / p99 if p99 > 0 else 1.0
            log.info("display scale %.4g (CestImageScale %g)", self.display_scale,
                     float(self.params["CestImageScale"]))
        return np.clip(image * self.display_scale, 0, 65535).astype(np.float32)

    def display_attributes(self):
        """Stored values are display units (slope 1), windowed 0 .. CestDisplayPeak."""
        peak = float(self.params["CestDisplayPeak"])
        return {"RescaleSlope": 1.0, "RescaleIntercept": 0.0,
                "WindowCenter": f"{peak / 2:g}", "WindowWidth": f"{peak:g}"}

    def gated(self, context, s, offset, acqs, ksp, traj, points, maps):
        """Cine of offset `s` from its own train; [] (and the ungated image) when it fails."""
        p = self.params
        n_bins = int(p["CestCardiacBins"])
        fs = 1.0 / self.tr_s
        try:
            centre = int(np.argmin(np.hypot(traj[0, :, 0], traj[0, :, 1])))
            k = int(p["CestNavSamples"])
            nav = np.mean(np.abs(ksp[:, :, centre:centre + k]), axis=2)             # (TRs, coils)
            skip = 0
            if int(p["CestBurnInTRs"]) == 0:
                skip = estimate_burnin(nav) or 0
            if (len(nav) - skip) / fs < MIN_GATING_SECONDS:
                raise ValueError(f"{(len(nav) - skip) / fs:.1f} s of steady state is too short")
            lines = [int(a.idx.kspace_encode_step_1) for a in acqs[skip:]]
            phase, info = cardiac_phase(nav[skip:], lines, fs, float(p["CestHeartRateBpm"]),
                                        float(p["CestHRTolBpm"]))
        except Exception as error:                                       # noqa: BLE001
            log.warning("offset %d (%+.2f ppm): self-gating failed (%s); ungated image only",
                        s + 1, offset, error)
            return []
        log.info("offset %d (%+.2f ppm): self-gated PC%d, %.0f bpm, %d beats, cv %.2f, burn-in %d TRs%s",
                 s + 1, offset, info["pc"], info["hr_bpm"], info["n_triggers"], info["cv"], skip,
                 "" if info["in_window"] else "  OUTSIDE THE HR WINDOW")

        centres = np.linspace(-np.pi, np.pi, n_bins, endpoint=False) + np.pi / n_bins
        dist = np.abs(np.angle(np.exp(1j * (phase[:, None] - centres[None, :]))))
        member = np.argmin(dist, axis=1)
        ksp_s, pts_s = ksp[skip:], points[skip:]
        cine = []
        for b in range(n_bins):
            sel = np.flatnonzero(member == b)
            if sel.size < 2:
                cine.append(np.zeros(self.shape, np.float32))
                continue
            pts_b = pts_s[sel]
            dcf_b = self.memo(context, ("spspiral-cest", "density", digest(pts_b)),
                                     lambda pts_b=pts_b: self.on_device(density, pts_b, self.shape),
                                     what="bin density compensation")
            cine.append(np.abs(self.on_device(combined_image, ksp_s[sel], pts_b, dcf_b, maps,
                                              self.shape)))
        self.cines[s] = cine

        desc = (f"CEST cine {n_bins} bins self-gated "
                f"{int(round(p['CestHeartRateBpm']))}+-{int(round(p['CestHRTolBpm']))} bpm")[:64]
        out = [ReconResult(self.displayed(img), reference=self.reference, series_index=SERIES_CINE,
                           image_index=s * n_bins + b,
                           attributes={"SeriesDescription": desc, **self.display_attributes()})
               for b, img in enumerate(cine)]
        rgb = gating_plot(info, fs, f"offset {offset:+g} ppm")
        if rgb is not None:
            out.append(ReconResult(rgb, reference=self.reference, series_index=SERIES_GATING_PLOT,
                                   image_index=s, image_type="rgb",
                                   attributes={"SeriesDescription": "CEST self-gating QC"}))
        return out

    def finish(self, context):
        if not self.done and self.images:
            log.warning("series ended with %d of %d offsets: no CEST maps", len(self.images),
                        len(self.offsets))
        return None

    def cest_results(self, context, data):
        sets = sorted(self.images)
        if len(sets) < 2:                 # single-offset protocol: nothing to normalise or pair
            log.info("single offset: offset image only, no CEST maps")
            return []
        stack = np.stack([self.images[i] for i in sets])
        res = analyse(self.offsets[sets], stack, self.params, self.f0_hz)
        ref = self.reference
        out = []

        z_desc = (f"CEST Z [%] {res['offsets'][0]:g}..{res['offsets'][-1]:g} ppm "
                  f"norm {res['norm']}")
        asym_desc = describe("CEST MTRasym [%]", sorted(res["pairs"]), "ppm")
        asym_b0_desc = describe("CEST MTRasym B0corr [%]", sorted(res["pairs_b0"]), "ppm")

        def as_float(img, scale=1.0):
            return np.nan_to_num(np.asarray(img) * scale, nan=0.0).astype(np.float32)

        for i, (o, z) in enumerate(zip(res["offsets"], res["z"])):
            out.append(ReconResult(as_float(z, 100.0), reference=ref, series_index=SERIES_Z, image_index=i,
                                   attributes={"SeriesDescription": z_desc,
                                               "WindowCenter": "50", "WindowWidth": "100",
                                               **RESCALE_PERCENT}))
        for i, (x, img) in enumerate(sorted(res["pairs"].items())):
            out.append(ReconResult(as_float(img, 100.0), reference=ref, series_index=SERIES_MTRASYM,
                                   image_index=i, attributes={"SeriesDescription": asym_desc,
                                                         "WindowCenter": "0", "WindowWidth": "20",
                                                         **RESCALE_SIGNED_PERCENT}))
            log.info("MTRasym %.2f ppm: mask mean %.2f %%", x, 100 * np.nanmean(img))
        if res["b0_hz"] is not None:
            try:                                  # leave B0 for later series of the exam (e.g. MRF)
                from pulserver.recon import ExamImage
                context.b0_map = ExamImage(res["b0_hz"].astype(np.float32)[None], "",
                                           geometry_of(context.header, self.reference))
                log.info("B0 map left in the exam for later series")
            except Exception as error:            # noqa: BLE001
                log.warning("could not store the B0 map in the exam (%s)", error)
            out.append(ReconResult(as_float(res["b0_hz"]), reference=ref, series_index=SERIES_B0,
                                   attributes={"SeriesDescription": "CEST B0 [Hz] (Z-spectrum water dip)",
                                               "WindowCenter": "0", "WindowWidth": "200",
                                               **RESCALE_HZ}))
            for i, (x, img) in enumerate(sorted(res["pairs_b0"].items())):
                out.append(ReconResult(as_float(img, 100.0), reference=ref, series_index=SERIES_MTRASYM_B0,
                                       image_index=i,
                                       attributes={"SeriesDescription": asym_b0_desc,
                                                   "WindowCenter": "0", "WindowWidth": "20",
                                                   **RESCALE_SIGNED_PERCENT}))
                log.info("B0-corrected MTRasym %.2f ppm: mask mean %.2f %%", x, 100 * np.nanmean(img))
            rgb = plot_rgb(res, f"spiral CEST: {len(res['offsets'])} offsets, mask mean")
            if rgb is not None:
                out.append(ReconResult(rgb, reference=ref, series_index=SERIES_PLOT, image_type="rgb",
                                       attributes={"SeriesDescription": "CEST Z-spectrum plot"}))
        return out


PLUGIN = SpiralCestRecon()
