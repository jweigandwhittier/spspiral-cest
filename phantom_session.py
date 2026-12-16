#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phantom test-retest: process ONE session (one scanner, one full reset or a
back-to-back repeat) into per-vial AREX, B0 and QC values, and append them to a
long-format table shared by every session of the campaign.

    raw Z-spectrum + .seq  ->  one image per offset (adjoint NUFFT, no delay, cached)
                           ->  vial ROIs on the M0 image (seed click; wall fit and margin fixed)
                           ->  per-vial Z-spectrum (far-offset reference)
                           ->  B0 per vial (Lorentzian water fit, ROI mean and pixelwise)
                           ->  AREX over CR_WINDOW with the session's per-vial T1
                           ->  results/phantom_retest/<session_id>/ + sessions.csv (one row per vial)

The ANALYSIS block is the frozen part of the pipeline: change it only between
campaigns, never between sessions. Its hash and the git commit are written with
every row, so the statistics can verify that all sessions share one pipeline.

Vial labels: click the vials in the fixed physical order (e.g. clockwise from
the marked position). The script checks the labels against the campaign's first
session on the same scanner (Z-spectrum shape and T1) and warns if two vials
look swapped.

Run with an interactive backend (e.g. `%matplotlib qt` in Spyder). Only the
seed click is interactive; the +/- margin keys in the picker are ignored here.
"""

# %% Step 0: Session configuration (edit for every session)
SESSION = dict(
    session_id='siemens_d1_r1_a',     # unique; e.g. <scanner>_d<day>_r<reset>_<a|b>
    scanner='siemens',                # 'ge' | 'siemens'
    date='2027-01-05',
    day=1,                            # campaign day index
    reset=1,                          # full reset (reposition + re-adjust) index within the day
    repeat=0,                         # 0 = first acquisition after the reset, 1 = back-to-back repeat
    # Siemens: the combined ZSPEC .dat. GE: folder with one subfolder (one .h5) per offset.
    data='/Volumes/JWW-BIC/Phantom_Retest/siemens_d1_r1/meas_MIDxxxxx_zspec_gauss.dat',
    seq='/Volumes/JWW-BIC/Phantom_Retest/continuous_spiral_zspec_gauss.seq',
    offsets_ppm=None,                 # GE: acquisition order (from the .entry files); Siemens: None -> seq 'Offsets_ppm'
    n_skip_readouts=0,                # Siemens: leading readouts to discard, if any
    t1_csv='results/t1_series/vial_t1.csv',   # this session's per-vial T1, same vial labels
    t1_column='roi_fit_t1_ms',
    b0_tesla=3.00,                    # field strength used to convert ppm <-> Hz
    temp_before_c=None,               # outer-container temperature, before / after
    temp_after_c=None,
    center_freq_hz=None,              # scanner centre frequency for this series
    notes='',
)

# %% Frozen analysis parameters (identical for every session of the campaign)
ANALYSIS = dict(
    trajectory_delay_s=0.0,
    m0_thresh_ppm=50.0,               # |offset| >= this is the M0 reference
    far_ppm=9.5,                      # Z normalised to the mean of |offset| >= this
    cr_window_ppm=(1.6, 2.2),         # AREX averaged over this (water-referenced, positive side)
    b0_fit_half_width_ppm=0.6,        # ppm either side of the dip for the Lorentzian water fit
    b0_programmed_t=3.00,             # B0 used by continuous_spiral.py to convert ppm -> Hz
    readout_correction=False,         # R1_app = R1 - ln(cos(flip))/TR
    n_vials=5,
    max_vial_radius_mm=20.0,          # longest ray for wall detection
    roi_margin_px=1.5,                # fitted wall radius minus this = ROI radius (fixed)
    min_roi_radius_px=1.0,
    label_check_rms_z=0.05,           # Z-spectrum RMS distance that flags a possible label swap
    label_check_t1_frac=0.15,         # relative T1 change that flags a possible label swap
)

CAMPAIGN_DIR = 'results/phantom_retest'
USE_CACHE = True
OVERWRITE = False                     # True: replace this session's rows in sessions.csv


# %% Step 1: Setup
import os
import json
import hashlib
import subprocess
import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, linear_sum_assignment

from utils import extract_raw, recon, vial_roi

GAMMA_HZ_T = 42.577478e6
A = ANALYSIS
scanner = SESSION['scanner']
assert scanner in ('ge', 'siemens'), "scanner must be 'ge' or 'siemens'"
sid = SESSION['session_id']
sess_dir = os.path.join(CAMPAIGN_DIR, sid)
table_fn = os.path.join(CAMPAIGN_DIR, 'sessions.csv')
os.makedirs(sess_dir, exist_ok=True)

analysis_hash = hashlib.sha1(json.dumps(A, sort_keys=True).encode()).hexdigest()[:10]


def git_state():
    """(commit, dirty) of the repo this script lives in; ('unknown', True) if git fails."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=here,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown', True
    try:   # can fail on iCloud-evicted files ("Resource deadlock avoided"): then treat as dirty
        status = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=here,
                                capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(status)
    except (OSError, subprocess.CalledProcessError):
        print('WARNING: git status failed (cloud-only files in the repo?); marking the run as dirty.')
        return commit, True


commit, dirty = git_state()
print(f'Session {sid} ({scanner}) | analysis {analysis_hash} | commit {commit}'
      + (' (UNCOMMITTED CHANGES)' if dirty else ''))
if dirty:
    print('WARNING: tracked files have uncommitted changes. For the campaign, run from a clean, tagged commit.')

if os.path.exists(table_fn) and not OVERWRITE:
    prev = np.genfromtxt(table_fn, delimiter=',', names=True, dtype=None, encoding=None)
    if sid in set(np.atleast_1d(prev['session_id']).astype(str)):
        raise SystemExit(f'{sid} is already in {table_fn}. Use a new session_id, or set OVERWRITE = True.')


# %% Step 2: Sequence info and raw data -> one image per offset (cached)
seq = extract_raw.load_seq(SESSION['seq'])
defs = seq.definitions
nx = int(defs['Nx'])
fov = float(np.atleast_1d(defs['FOV'])[0])
n_adc = int(defs['MaxAdcSegmentLength'])
n_trs = int(defs['N_TRs_per_offset'] if 'N_TRs_per_offset' in defs else defs['N_TRs'])
pislquant = int(defs.get('pislquant', 0))
if SESSION['offsets_ppm'] is not None:
    offsets_acq = np.asarray(SESSION['offsets_ppm'], dtype=float)
else:
    offsets_acq = np.atleast_1d(np.asarray(defs['Offsets_ppm'], dtype=float))
n_offsets = len(offsets_acq)
print(f'{n_offsets} offsets x {n_trs} TRs, {n_adc} ADC samples, Nx={nx}, FOV={fov * 1e3:.0f} mm')


def _natural_key(s):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def load_kspace_ge(data_dir):
    """[offsets, samples, TRs, coils] from one .h5 per subfolder, calibration TRs dropped."""
    folders = sorted((f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))),
                     key=_natural_key)
    if len(folders) != n_offsets:
        raise ValueError(f'{len(folders)} scan folders but {n_offsets} offsets.')
    main_start = 1 + pislquant
    ksp = []
    for folder in folders:
        path = os.path.join(data_dir, folder)
        h5 = [f for f in os.listdir(path) if f.endswith('.h5')]
        if len(h5) != 1:
            raise ValueError(f'Expected exactly one .h5 file in {path}, found {len(h5)}')
        _, k, _, _ = extract_raw.extract_kspace(os.path.join(path, h5[0]))
        ksp.append(np.asarray(k)[:, main_start:main_start + n_trs, :])
    return np.array(ksp)


def load_kspace_siemens(data_fn, n_skip):
    """[offsets, samples, TRs, coils] from one combined .dat (offsets back-to-back)."""
    _, k, _, _ = extract_raw.extract_kspace(data_fn)
    k = np.asarray(k)[:, n_skip:, :]
    n_samp, n_ro, n_coils = k.shape
    if n_ro != n_offsets * n_trs:
        raise ValueError(f'Raw has {n_ro} readouts after skipping {n_skip}, expected '
                         f'{n_offsets} x {n_trs} = {n_offsets * n_trs}.')
    return k.reshape(n_samp, n_offsets, n_trs, n_coils).transpose(1, 0, 2, 3)


def trajectory():
    k_traj_adc, _, _, _, _ = seq.calculate_kspace(trajectory_delay=A['trajectory_delay_s'])
    if scanner == 'siemens':      # golden-angle train restarts at every offset
        k_traj_adc = k_traj_adc[:, :n_adc * n_trs]
    return recon.get_rotated_trajectory(seq, k_traj_adc, n_adc, n_trs, pislquant)


cache_fn = os.path.join(sess_dir, 'recon_cache.npz')
image_stack = None
if USE_CACHE and os.path.exists(cache_fn):
    c = np.load(cache_fn, allow_pickle=True)
    if (c['image_stack'].shape[0] == n_offsets and np.allclose(c['offsets_acq'], offsets_acq)
            and str(c['data_fn']) == str(SESSION['data']) and str(c['seq_fn']) == str(SESSION['seq'])
            and float(c['trajectory_delay_s']) == A['trajectory_delay_s']):
        image_stack = c['image_stack']
        print(f'Loaded cached recon from {cache_fn}')
if image_stack is None:
    kx_full, ky_full = trajectory()
    ksp_all = (load_kspace_ge(SESSION['data']) if scanner == 'ge'
               else load_kspace_siemens(SESSION['data'], SESSION['n_skip_readouts']))
    image_stack = np.array([recon.adjoint_nufft_from_traj(ksp_all[i], kx_full, ky_full, nx, fov)
                            for i in range(n_offsets)])
    np.savez(cache_fn, image_stack=image_stack, offsets_acq=offsets_acq,
             data_fn=str(SESSION['data']), seq_fn=str(SESSION['seq']),
             trajectory_delay_s=A['trajectory_delay_s'])
mag = np.abs(image_stack).astype(float)


# %% Step 3: Offset bookkeeping
m0_idx = np.flatnonzero(np.abs(offsets_acq) >= A['m0_thresh_ppm'])
if len(m0_idx) == 0:
    raise ValueError('No M0 offset in this acquisition.')
non_m0 = np.setdiff1d(np.arange(n_offsets), m0_idx)
# Repeated saturation offsets: the last acquisition goes into the spectrum, earlier ones are drift checks
extra_idx, extra_match = [], []
for i in non_m0:
    later = [j for j in non_m0 if j > i and np.isclose(offsets_acq[j], offsets_acq[i])]
    if later:
        extra_idx.append(i)
        extra_match.append(later[-1])
sat_idx = np.setdiff1d(non_m0, extra_idx)
order = sat_idx[np.argsort(offsets_acq[sat_idx])]
offs_nom = offsets_acq[order]
ppm = offs_nom * A['b0_programmed_t'] / SESSION['b0_tesla']
far = np.abs(offs_nom) >= A['far_ppm']
if not far.any():
    raise ValueError(f"No saturated offsets with |offset| >= {A['far_ppm']} ppm.")
hz_per_ppm = GAMMA_HZ_T * SESSION['b0_tesla'] * 1e-6

img_m0 = mag[m0_idx].mean(axis=0)
img_far = mag[order][far].mean(axis=0)
sat = mag[order]                                    # [n_off, ny, nx], sorted offsets


# %% Step 4: Vial ROIs (seed click only; wall fit and margin are fixed)
max_r_px = A['max_vial_radius_mm'] * 1e-3 / (fov / nx)
res = vial_roi.pick_vials(img_m0, max_r_px, margin=A['roi_margin_px'],
                          title_prefix=f'{sid}: click vials in label order')
vials = res['vials']
if len(vials) != A['n_vials']:
    raise SystemExit(f"Picked {len(vials)} vials, expected {A['n_vials']}.")
roi_radii = np.array([max(v['radius'] - A['roi_margin_px'], A['min_roi_radius_px']) for v in vials])
masks = np.array([vial_roi.disk_mask(img_m0.shape, v['center'], r) for v, r in zip(vials, roi_radii)])
res.update(masks=masks, roi_radii=roi_radii, margin=A['roi_margin_px'])   # override any live +/- edits
if np.any(masks.sum(axis=0) > 1):
    raise ValueError('Vial ROIs overlap; check the seed clicks.')
vial_roi.save_roi_overlay(img_m0, res, os.path.join(sess_dir, 'vial_rois.png'), title=f'{sid} ROIs')


# %% Step 5: Per-vial Z-spectra, B0 and AREX
def water_shift(ppm, z, half_width):
    """Water frequency [ppm] from a Lorentzian fit of the dip (nan if it fails)."""
    x0 = ppm[np.argmin(z)]
    sel = np.abs(ppm - x0) <= half_width
    if sel.sum() < 5:
        return np.nan
    xs, zs = ppm[sel], z[sel]

    def resid(p):
        d, a, g, c = p
        return c - a * g ** 2 / (g ** 2 + (xs - d) ** 2) - zs
    try:
        return least_squares(resid, [x0, max(1 - zs.min(), 0.05), 0.4, 1.0],
                             bounds=([x0 - half_width, 0, 0.02, 0.5],
                                     [x0 + half_width, 1.5, 3.0, 1.5])).x[0]
    except ValueError:
        return np.nan


def arex_window(ppm, z, d0, r1, window, n=61):
    """AREX = R1 (1/Z(d0+dw) - 1/Z(d0-dw)) averaged over the window."""
    xw = np.linspace(*window, n)
    zp, zm = np.interp(d0 + xw, ppm, z), np.interp(d0 - xw, ppm, z)
    return float(np.mean(r1 * (1 / zp - 1 / zm)))


def read_seq_sat(seq_fn):
    """TR, flip and CW-equivalent saturation B1rms over one TR from the .seq text."""
    sec, d, rf, shapes, cur = None, {}, {}, {}, None
    with open(seq_fn) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            if s.startswith('['):
                sec = s
                continue
            if sec == '[DEFINITIONS]':
                k, *v = s.split()
                d[k] = v
            elif sec == '[RF]':
                p = s.split()
                rf[int(p[0])] = p
            elif sec == '[SHAPES]':
                if s.startswith('shape_id'):
                    cur = int(s.split()[1])
                    shapes[cur] = dict(n=None, v=[])
                elif s.startswith('num_samples'):
                    shapes[cur]['n'] = int(s.split()[1])
                else:
                    shapes[cur]['v'].append(float(s))

    def decompress(v, n):
        v = np.asarray(v)
        if len(v) == n:
            return v
        w, i = [], 0
        while i < len(v):
            if i < len(v) - 2 and v[i] == v[i + 1]:
                w += [v[i]] * (int(v[i + 2]) + 2)
                i += 3
            else:
                w.append(v[i])
                i += 1
        return np.cumsum(w)

    prep = [p for p in rf.values() if p[-1] == 'p']
    if not prep:
        raise ValueError(f'No preparation RF pulse found in {seq_fn}')
    p = prep[0]
    amp = float(p[1])
    mag_ = np.abs(decompress(shapes[int(p[2])]['v'], shapes[int(p[2])]['n']))
    rf_raster = float(d.get('RadiofrequencyRasterTime', ['1e-6'])[0])
    if int(p[4]) == 0:
        dt = np.full(len(mag_), rf_raster)
    else:
        t = decompress(shapes[int(p[4])]['v'], shapes[int(p[4])]['n']) * rf_raster
        dt = np.diff(np.append(t, t[-1] + rf_raster))
    tr = float(d['TR'][0])
    energy = np.sum((amp * mag_) ** 2 * dt)
    return dict(tr=tr, flip_deg=float(d['FlipAngle'][0]),
                b1rms_tr_uT=np.sqrt(energy / tr) / GAMMA_HZ_T * 1e6)


acq = read_seq_sat(SESSION['seq'])
r_ro = (-np.log(np.cos(np.deg2rad(acq['flip_deg']))) / acq['tr']) if A['readout_correction'] else 0.0

t1_tab = np.genfromtxt(SESSION['t1_csv'], delimiter=',', names=True)
t1_s = {int(v): float(t) * 1e-3 for v, t in zip(np.atleast_1d(t1_tab['vial']),
                                                np.atleast_1d(t1_tab[SESSION['t1_column']]))}
missing = [v for v in range(1, A['n_vials'] + 1) if v not in t1_s]
if missing:
    raise ValueError(f"{SESSION['t1_csv']} has no T1 for vial(s) {missing}.")

rows, z_all, b0_maps = [], [], np.full(img_m0.shape, np.nan)
for i, m in enumerate(masks):
    label = i + 1
    ref = img_far[m].mean()
    z = sat[:, m].mean(axis=1) / ref                       # ratio of ROI means
    z_all.append(z)
    d0 = water_shift(ppm, z, A['b0_fit_half_width_ppm'])  # ROI-mean water shift [ppm]

    zpix = sat[:, m] / sat[far][:, m].mean(axis=0)          # pixelwise Z
    shifts = np.array([water_shift(ppm, zpix[:, j], A['b0_fit_half_width_ppm'])
                       for j in range(zpix.shape[1])])
    b0_maps[m] = shifts
    ok = np.isfinite(shifts)

    r1 = 1 / t1_s[label] + r_ro
    arex = arex_window(ppm, z, d0, r1, A['cr_window_ppm']) if np.isfinite(d0) else np.nan

    drift = [mag[e][m].mean() / ref - mag[j][m].mean() / ref for e, j in zip(extra_idx, extra_match)]

    rows.append(dict(
        session_id=sid, scanner=scanner, date=SESSION['date'], day=SESSION['day'],
        reset=SESSION['reset'], repeat=SESSION['repeat'], vial=label,
        arex_s=arex, t1_ms=t1_s[label] * 1e3, r1_used_s=r1,
        b0_roi_ppm=d0, b0_roi_hz=d0 * hz_per_ppm,
        b0_pix_mean_hz=np.mean(shifts[ok]) * hz_per_ppm if ok.any() else np.nan,
        b0_pix_sd_hz=np.std(shifts[ok], ddof=1) * hz_per_ppm if ok.sum() > 1 else np.nan,
        n_pix=int(m.sum()), n_pix_b0_ok=int(ok.sum()),
        m0_over_far=img_m0[m].mean() / ref,
        drift_dz_max=float(np.max(np.abs(drift))) if drift else np.nan,
        temp_before_c=SESSION['temp_before_c'], temp_after_c=SESSION['temp_after_c'],
        center_freq_hz=SESSION['center_freq_hz'], b1rms_tr_uT=acq['b1rms_tr_uT'],
        analysis_hash=analysis_hash, commit=commit, dirty=int(dirty),
    ))
    print(f"vial {label}: AREX {arex:.4f} s^-1 | T1 {t1_s[label] * 1e3:.0f} ms | "
          f"B0 {d0 * hz_per_ppm:+.1f} Hz (pix {rows[-1]['b0_pix_mean_hz']:+.1f} "
          f"± {rows[-1]['b0_pix_sd_hz']:.1f} Hz, {ok.sum()}/{m.sum()} px)")
z_all = np.array(z_all)


# %% Step 6: Label check against the campaign's first session on this scanner
def first_reference_session():
    if not os.path.exists(table_fn):
        return None
    t = np.genfromtxt(table_fn, delimiter=',', names=True, dtype=None, encoding=None)
    t = t[(np.atleast_1d(t['scanner']).astype(str) == scanner)
          & (np.atleast_1d(t['session_id']).astype(str) != sid)]
    return None if len(t) == 0 else str(t['session_id'][0])


ref_sid = first_reference_session()
label_flags = []
if ref_sid is None:
    print('First session on this scanner: it becomes the label reference.')
else:
    r = np.load(os.path.join(CAMPAIGN_DIR, ref_sid, 'session.npz'), allow_pickle=True)
    grid = np.linspace(max(ppm.min(), r['ppm'].min()), min(ppm.max(), r['ppm'].max()), 200)
    zi = np.array([np.interp(grid, ppm, z) for z in z_all])
    zr = np.array([np.interp(grid, r['ppm'], z) for z in r['z']])
    cost = np.sqrt(((zi[:, None, :] - zr[None, :, :]) ** 2).mean(axis=2))  # [this vial, ref vial]
    _, assign = linear_sum_assignment(cost)
    t1_ref = r['t1_ms']
    for i in range(A['n_vials']):
        if assign[i] != i:
            label_flags.append(f'vial {i + 1}: Z-spectrum matches reference vial {assign[i] + 1} best')
        if cost[i, i] > A['label_check_rms_z']:
            label_flags.append(f'vial {i + 1}: Z-spectrum RMS distance {cost[i, i]:.3f} from reference')
        dt1 = abs(rows[i]['t1_ms'] - t1_ref[i]) / t1_ref[i]
        if dt1 > A['label_check_t1_frac']:
            label_flags.append(f'vial {i + 1}: T1 differs {dt1 * 100:.0f}% from reference')
    if label_flags:
        print(f'WARNING: possible label problem vs {ref_sid}:\n  ' + '\n  '.join(label_flags))
    else:
        print(f'Vial labels consistent with {ref_sid}.')
for row in rows:
    row['label_check'] = 'flag' if label_flags else ('reference' if ref_sid is None else 'ok')


# %% Step 7: Save session outputs and append to the campaign table
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for i, z in enumerate(z_all):
    axs[0].plot(ppm, z, '.-', ms=3, color=res['colors'][i], label=f'vial {i + 1}')
axs[0].invert_xaxis(); axs[0].set_xlabel('offset [ppm]'); axs[0].set_ylabel(r'$Z$ (far ref.)')
axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
im = axs[1].imshow(b0_maps * hz_per_ppm, cmap='RdBu_r')
fig.colorbar(im, ax=axs[1], label='B0 [Hz]'); axs[1].set_axis_off(); axs[1].set_title('pixelwise B0 in ROIs')
fig.suptitle(sid); fig.tight_layout()
fig.savefig(os.path.join(sess_dir, 'zspectra_b0.png'), dpi=150)

np.savez(os.path.join(sess_dir, 'session.npz'),
         session=json.dumps(SESSION), analysis=json.dumps(A), analysis_hash=analysis_hash,
         commit=commit, dirty=dirty, offsets_nominal_ppm=offs_nom, ppm=ppm, z=z_all,
         t1_ms=np.array([r_['t1_ms'] for r_ in rows]), arex_s=np.array([r_['arex_s'] for r_ in rows]),
         b0_map_ppm=b0_maps, img_m0=img_m0, img_far=img_far, images_sat=sat.astype(np.float32),
         **vial_roi.roi_geometry(res))
with open(os.path.join(sess_dir, 'session.json'), 'w') as fh:
    json.dump(dict(session=SESSION, analysis=A, analysis_hash=analysis_hash, commit=commit, dirty=dirty,
                   processed=datetime.datetime.now().isoformat(timespec='seconds'),
                   label_reference=ref_sid, label_flags=label_flags), fh, indent=2)

cols = list(rows[0])
lines = []
if os.path.exists(table_fn):
    with open(table_fn) as fh:
        header, *old = fh.read().splitlines()
    if header.split(',') != cols:
        raise ValueError(f'{table_fn} has different columns; start a new campaign table.')
    lines = [ln for ln in old if ln.split(',')[0] != sid]       # OVERWRITE replaces this session
fmt = lambda v: '' if v is None else (f'{v:.6g}' if isinstance(v, float) else str(v))
lines += [','.join(fmt(r_[c]) for c in cols) for r_ in rows]
with open(table_fn, 'w') as fh:
    fh.write(','.join(cols) + '\n' + '\n'.join(lines) + '\n')
print(f'Saved {sess_dir}/ and appended {len(rows)} rows to {table_fn}')
plt.show()
