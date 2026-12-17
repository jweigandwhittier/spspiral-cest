#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One phantom study session (Siemens): T1 per vial + Z-spectra per vial + water shift + Cr AREX.

Per session (study plan: T1 map + full Z-spectrum + B0 map, same scanner, same day):
  1. Session identity (scanner serial + date) and the proton frequency f0 are read from the ZSPEC twix
     header. Nothing about the scanner or the field is entered by hand.
  2. T1: a cached T1 result for the same scanner and the same day is used if it exists; otherwise T1 is
     reconstructed and fitted from the inversion-recovery raw data (.dat) exactly as recon_t1_series.py
     does (GRAPPA, phase-sensitive signed IR fit; utils/t1_raw.py). The IR files must be from that scanner
     and day; TI comes from each file's header. Vials are picked on the longest-TI image and the result
     is cached for the rest of the session.
  3. Z-spectrum recon from the combined ZSPEC .dat, optionally with a global demodulation frequency
     found on M0 (sharpest image), applied to every offset.
  4. True ppm axis: the .seq turned the nominal ppm into Hz with its own (programmed) frequency; the
     offsets are re-expressed in ppm of the scanner's actual f0.
  5. Vials on M0; ROI-mean Z-spectra; per-vial water shift (Lorentzian fit of the dip, as in
     compare_arex.py); Cr AREX = R1 * (1/Z(+dw) - 1/Z(-dw)) over CR_WINDOW, R1 from the session T1.
  6. Export: one .npz per session (compatible with compare_arex.py: z_mean is the RAW, unshifted
     spectrum), per-vial summary CSV, spectra CSV, figures.

TEST_RUN = True writes only under TEST_ROOT (session outputs and T1 cache); it may read the campaign
T1 cache but never writes there. Campaign runs refuse to overwrite an existing session unless
OVERWRITE_SESSION = True.

Run cell by cell in Spyder with an interactive backend (`%matplotlib qt`) for the vial pickers;
picker controls are listed in utils/vial_roi.py.
"""

# %% Step 0: Parameters
import os
import pickle
import datetime
import numpy as np
import matplotlib.pyplot as plt

# --- Run mode / output isolation
TEST_RUN = True                      # True: everything written under TEST_ROOT only
CAMPAIGN_ROOT = 'results/campaign'   # study outputs: <root>/sessions/<serial>_<date>/, <root>/t1_cache/<serial>_<date>/
TEST_ROOT = 'results/_test'
run_label = 'zspec_gauss'            # name of this Z-spectrum acquisition within the session
OVERWRITE_SESSION = False            # campaign runs: allow replacing an existing session result

# --- Z-spectrum data
data_fn = '/Volumes/JWW-BIC/Phantom_Test/meas_MID00046_FID63086_pulseq_test_gauss.dat'  # combined ZSPEC .dat
seq_fn = '/Volumes/JWW-BIC/Phantom_Test/continuous_spiral_zspec_gauss.seq'             # matching .seq
N_SKIP_READOUTS = 0          # leading readouts in the .dat to discard, if any
USE_RECON_CACHE = True       # reuse the Z-spectrum recon if data + demodulation settings are unchanged

# --- T1 (inversion recovery from raw data; reconstruction and fit as recon_t1_series.py)
T1_RAW = None                # the IR .dat files (list), or a folder: every .dat in it whose header has an
                             # inversion time. Only needed if no T1 cache for this scanner + day exists yet.
T1_FORCE_RECOMPUTE = False   # True: refit from T1_RAW even if a cache exists (replaces that cache)
T1_REUSE_ROIS = None         # path to a saved t1_vial_rois.pkl to reuse instead of picking
T1_MAX_VIAL_RADIUS_PX = 15   # picker: longest ray [px] (as recon_t1_series.py)
T1_FIT_MAX_MS = 5000.0       # T1 fit upper bound [ms] (as recon_t1_series.py)

# --- Global demodulation (frequency found on M0, applied to every offset)
DEMOD = True
DF_COARSE_RANGE_HZ = (-200, 200)
DF_COARSE_STEP_HZ = 10.0
DF_FINE_HALFWIDTH_HZ = 12.0
DF_FINE_STEP_HZ = 1.0
DF_OVERRIDE_HZ = None        # a number: skip the sweep and use it

# --- Z-spectrum vials and analysis
M0_THRESH_PPM = 50.0         # |offset| >= this: M0 scans
NORM_REF = 'm0'              # Z = M_sat / M0 ('m0') or / mean of the far offsets ('far')
FAR_PPM = 9.5                # far offsets: |nominal offset| >= this
MAX_VIAL_RADIUS_MM = 100
MARGIN_PX = 1.5
REUSE_ROIS = None            # path to a saved *_vial_rois.pkl to reuse instead of picking
VIAL_MAP = None              # Z-spectrum vial i -> T1 vial VIAL_MAP[i] (1-based); None: same order
B0_FIT_HALF_WIDTH = 0.6      # ppm either side of the dip for the Lorentzian water fit (as compare_arex.py)
CR_WINDOW = (1.6, 2.2)       # ppm (water-referenced, true ppm); AREX averaged over this

# %% Step 0b: Session identity + output folders
# The scanner serial and the session date come from the ZSPEC twix header (FrameOfReference /
# DeviceSerialNumber), f0 from its lFrequency. Check: serial, date and f0 printed below.
from utils import extract_raw, recon, vial_roi, demod, session_id, t1_raw

sid = session_id.twix_identity(data_fn)
if not (sid['serial'] and sid['date']):
    raise RuntimeError(f'Could not read scanner serial / date from the twix header of {data_fn}: {sid}')
session = f'{sid["serial"]}_{sid["date"]}'
print(f'Session {session}: scanner {sid["model"] or "?"} #{sid["serial"]}, date {sid["date"]}, '
      f'f0 (twix) {sid["f0_hz"] / 1e6 if sid["f0_hz"] else float("nan"):.6f} MHz')


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


if _inside(TEST_ROOT, CAMPAIGN_ROOT) or _inside(CAMPAIGN_ROOT, TEST_ROOT):
    raise RuntimeError(f'TEST_ROOT ({TEST_ROOT}) and CAMPAIGN_ROOT ({CAMPAIGN_ROOT}) overlap. Use separate trees.')
write_root = TEST_ROOT if TEST_RUN else CAMPAIGN_ROOT
label = f'TEST_{run_label}' if TEST_RUN else run_label
out_dir = os.path.join(write_root, 'sessions', session, run_label)
t1_cache_write = os.path.join(write_root, 't1_cache', session)
t1_cache_read = [t1_cache_write] + ([os.path.join(CAMPAIGN_ROOT, 't1_cache', session)] if TEST_RUN else [])
spectra_fn = os.path.join(out_dir, f'{label}_session.npz')
if not TEST_RUN and os.path.exists(spectra_fn) and not OVERWRITE_SESSION:
    raise RuntimeError(f'Session result already exists: {spectra_fn}. Set OVERWRITE_SESSION = True to replace it.')
os.makedirs(out_dir, exist_ok=True)
print(f'{"TEST RUN" if TEST_RUN else "CAMPAIGN RUN"}: session outputs -> {os.path.realpath(out_dir)}')
if TEST_RUN:
    with open(os.path.join(out_dir, 'TEST_RUN.txt'), 'w') as fh:
        fh.write(f'Test run {datetime.datetime.now().isoformat(timespec="seconds")}\n'
                 f'data_fn = {data_fn}\nseq_fn = {seq_fn}\nNot campaign data. Safe to delete.\n')

# %% Step 1: T1 per vial (cache for this scanner + day, else recon + fit from the IR raw data)
# Cache: <root>/t1_cache/<serial>_<date>/ with t1_session.npz, vial_t1.csv (same columns as
# recon_t1_series.py), t1_vial_rois.pkl and a figure. Test runs read the test cache, then the campaign
# cache (read-only), and write only the test cache.
t1_hit = None
if not T1_FORCE_RECOMPUTE:
    t1_hit = next((d for d in t1_cache_read if os.path.exists(os.path.join(d, 't1_session.npz'))), None)

if t1_hit:
    t1c = dict(np.load(os.path.join(t1_hit, 't1_session.npz'), allow_pickle=True))
    print(f'Using cached T1 for session {session}: {t1_hit} (computed {t1c["created"]}, '
          f'{len(t1c["vial_t1_ms"])} vials, {len(t1c["raw_files"])} IR files)')
else:
    if T1_RAW is None:
        raise RuntimeError(f'No T1 cache for scanner {sid["serial"]} on {sid["date"]} '
                           f'(looked in {t1_cache_read}). Set T1_RAW to this session\'s IR raw data.')
    if isinstance(T1_RAW, str) and os.path.isdir(T1_RAW):
        cand = sorted(os.path.join(T1_RAW, f) for f in os.listdir(T1_RAW) if f.lower().endswith('.dat'))
        ir_files = [f for f in cand if t1_raw.ti_ms_from_twix(f) is not None]
    else:
        ir_files = [T1_RAW] if isinstance(T1_RAW, str) else list(T1_RAW)
    if len(ir_files) < 3:
        raise RuntimeError(f'Need at least 3 IR files with an inversion time; found {len(ir_files)} in {T1_RAW}.')
    tis = np.array([t1_raw.ti_ms_from_twix(f) for f in ir_files], float)
    if np.any(~np.isfinite(tis)):
        raise RuntimeError(f'No inversion time for: {[f for f, t in zip(ir_files, tis) if not np.isfinite(t)]}')
    srt = np.argsort(tis); tis = tis[srt]; ir_files = [ir_files[i] for i in srt]
    ir_ids = [session_id.twix_identity(f) for f in ir_files]
    bad = [(os.path.basename(f), i['serial'], i['date']) for f, i in zip(ir_files, ir_ids)
           if (i['serial'], i['date']) != (sid['serial'], sid['date'])]
    if bad:
        raise RuntimeError(f'IR files not from scanner #{sid["serial"]} on {sid["date"]}: {bad}. '
                           'The study plan needs T1 from the same scanner and day.')
    res_px = t1_raw.base_resolution_from_twix(ir_files[0])
    if res_px is None:
        res_px = 64
        print('  NOTE: no sKSpace.lBaseResolution in the header; using 64 (as recon_t1_series.py).')
    print(f'  IR raw data: {len(ir_files)} files, TI {", ".join(f"{t:g}" for t in tis)} ms, matrix {res_px}, '
          f'scanner #{sid["serial"]}, {sid["date"]}')

    images_mag, images_complex = t1_raw.batch_reconstruct_t1_series(
        '', ir_files, tis, target_res=res_px)      # full paths: os.path.join('', f) == f
    ref_idx = int(np.argmax(tis))
    ref_img = images_mag[ref_idx]
    if T1_REUSE_ROIS:
        with open(T1_REUSE_ROIS, 'rb') as fh:
            t1_res = pickle.load(fh)
    else:
        t1_res = vial_roi.pick_vials(ref_img, T1_MAX_VIAL_RADIUS_PX, margin=MARGIN_PX,
                                     title_prefix=f'T1 session {session}: TI = {tis[ref_idx]:g} ms')
    images_signed, phase_ref_idx = t1_raw.restore_signed_t1_series(images_complex, tis)
    t1_map, t1_mask = t1_raw.calculate_t1_map(images_signed, images_mag, tis, max_t1=T1_FIT_MAX_MS)

    t1_masks = [np.asarray(m, bool) for m in t1_res['masks']]
    n_t1v = len(t1_masks)
    sig_t1, sig_t1_sd = vial_roi.roi_stats(images_signed, t1_masks)
    popt_all = np.full((n_t1v, 3), np.nan); se_all = np.full(n_t1v, np.nan)
    map_mean = np.full(n_t1v, np.nan); map_std = np.full(n_t1v, np.nan)
    for i, m in enumerate(t1_masks):
        popt, se = t1_raw._fit_ir(tis, sig_t1[i], max_t1=T1_FIT_MAX_MS)
        if popt is not None:
            popt_all[i], se_all[i] = popt, se
        vals = t1_map[m & (t1_map > 0)]
        if vals.size:
            map_mean[i], map_std[i] = vals.mean(), vals.std()

    os.makedirs(t1_cache_write, exist_ok=True)
    keep = {}
    for k, v in t1_res.items():
        try:
            pickle.dumps(v); keep[k] = v
        except Exception:
            pass
    keep['_img_shape'] = ref_img.shape
    with open(os.path.join(t1_cache_write, 't1_vial_rois.pkl'), 'wb') as fh:
        pickle.dump(keep, fh)
    ir_f0 = next((i['f0_hz'] for i in ir_ids if i['f0_hz']), None)
    t1c = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), session=session,
               serial=sid['serial'], date=sid['date'], raw_files=np.array(ir_files),
               ir_f0_hz=np.nan if ir_f0 is None else ir_f0, tis_ms=tis, matrix=res_px,
               images_mag=images_mag, images_complex=images_complex, images_signed=images_signed,
               phase_ref_ti_ms=tis[phase_ref_idx], t1_map_ms=t1_map, t1_mask=t1_mask, masks=np.array(t1_masks),
               signal_mean=sig_t1, signal_std=sig_t1_sd, vial_fit_params=popt_all,
               vial_t1_ms=popt_all[:, 2], vial_t1_se_ms=se_all, map_t1_mean_ms=map_mean, map_t1_std_ms=map_std,
               fit_max_ms=T1_FIT_MAX_MS, test_run=TEST_RUN)
    np.savez_compressed(os.path.join(t1_cache_write, 't1_session.npz'), **t1c)
    np.savetxt(os.path.join(t1_cache_write, 'vial_t1.csv'),
               np.column_stack([np.arange(1, n_t1v + 1), popt_all[:, 2], se_all, map_mean, map_std]),
               delimiter=',', header='vial,roi_fit_t1_ms,roi_fit_t1_se_ms,map_t1_mean_ms,map_t1_std_ms',
               comments='', fmt=['%d', '%.2f', '%.2f', '%.2f', '%.2f'])
    print(f'  Saved T1 cache for session {session} to {t1_cache_write}')

# T1 figure (cache or fresh): map with ROIs + per-vial signed IR curves with fits
vial_t1 = np.asarray(t1c['vial_t1_ms'], float)
n_t1v = len(vial_t1)
for i in range(n_t1v):
    print(f'  T1 vial {i + 1}: ROI fit {vial_t1[i]:.0f} ± {float(t1c["vial_t1_se_ms"][i]):.0f} ms | '
          f'map {float(t1c["map_t1_mean_ms"][i]):.0f} ± {float(t1c["map_t1_std_ms"][i]):.0f} ms')
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
im = axs[0].imshow(t1c['t1_map_ms'], cmap='inferno', vmin=0, vmax=4000)
for i, m in enumerate(t1c['masks']):
    axs[0].contour(m, levels=[0.5], colors='cyan', linewidths=0.8)
    cy, cx = np.argwhere(m).mean(axis=0)
    axs[0].text(cx, cy, str(i + 1), color='cyan', ha='center', va='center', fontsize=9, fontweight='bold')
plt.colorbar(im, ax=axs[0], fraction=0.046, label='T1 [ms]'); axs[0].set_title(f'T1 map (signed IR), session {session}')
axs[0].axis('off')
tt = np.linspace(0, float(np.max(t1c['tis_ms'])), 300)
for i in range(n_t1v):
    axs[1].errorbar(t1c['tis_ms'], t1c['signal_mean'][i], yerr=t1c['signal_std'][i], fmt='o', color=f'C{i}', ms=4)
    if np.all(np.isfinite(t1c['vial_fit_params'][i])):
        axs[1].plot(tt, t1_raw.ir_signed_model(tt, *t1c['vial_fit_params'][i]), '-', color=f'C{i}', lw=1,
                    label=f'vial {i + 1}: {vial_t1[i]:.0f} ms')
axs[1].axhline(0, color='0.5', lw=0.8); axs[1].set_xlabel('TI [ms]'); axs[1].set_ylabel('signed signal [a.u.]')
axs[1].legend(fontsize=8); axs[1].set_title('Per-vial signed IR fits (mean ± pixelwise SD)')
plt.tight_layout()
if not t1_hit:                                # a cache that was only read is never written to
    fig.savefig(os.path.join(t1_cache_write, 't1_map_and_fits.png'), dpi=150)
fig.savefig(os.path.join(out_dir, f'{label}_t1_map_and_fits.png'), dpi=150)
plt.show()

# %% Step 2a: Z-spectrum sequence info + recon cache check
seq = extract_raw.load_seq(seq_fn)
defs = seq.definitions
offsets_acq = np.atleast_1d(np.asarray(defs['Offsets_ppm'], dtype=float))   # nominal, acquisition order
nx = int(defs['Nx'])
fov = float(np.atleast_1d(defs['FOV'])[0])
n_adc = int(defs['MaxAdcSegmentLength'])
n_trs = int(defs['N_TRs_per_offset'] if 'N_TRs_per_offset' in defs else defs['N_TRs'])
n_offsets = len(offsets_acq)
print(f'{n_offsets} offsets x {n_trs} TRs, {n_adc} ADC samples, Nx={nx}, FOV={fov*1e3:.0f} mm')
m0_idx = np.flatnonzero(np.abs(offsets_acq) >= M0_THRESH_PPM)
if len(m0_idx) == 0:
    raise ValueError(f'No M0 offset (|offset| >= {M0_THRESH_PPM} ppm) in the sequence.')

demod_key = repr(dict(demod=DEMOD, rng=DF_COARSE_RANGE_HZ, cstep=DF_COARSE_STEP_HZ, fhw=DF_FINE_HALFWIDTH_HZ,
                      fstep=DF_FINE_STEP_HZ, override=DF_OVERRIDE_HZ, skip=N_SKIP_READOUTS))
cache_fn = os.path.join(out_dir, f'{label}_recon_cache.npz')
cache_ok = False
if USE_RECON_CACHE and os.path.exists(cache_fn):
    c = np.load(cache_fn, allow_pickle=True)
    if (c['image_stack'].shape[0] == n_offsets and np.allclose(c['offsets_acq'], offsets_acq)
            and str(c['data_fn']) == data_fn and str(c['demod_key']) == demod_key):
        image_stack, m0_nodemod = c['image_stack'], c['m0_nodemod']
        df_best, df_res = float(c['df_best']), c['df_res'].item()
        cache_ok = True
        print(f'Loaded cached Z-spectrum recon (demod {df_best:+.1f} Hz): Steps 2b-2c skip the recon.')
if not cache_ok:
    print('Reconstructing (no matching recon cache).')

# %% Step 2b: Trajectory, raw data, demodulation frequency
# Trajectory: the golden-angle train restarts at every offset; the first offset's readouts define it.
# Demodulation (optional): coarse-to-fine sweep on M0, sharpest image wins (utils/demod.py).
if not cache_ok:
    print('Computing k-space trajectory (full sequence, can take a while)...')
    k_traj_adc, _, _, _, t_adc = seq.calculate_kspace(trajectory_delay=0)
    k_traj_adc = k_traj_adc[:, :n_adc * n_trs]
    kx_full, ky_full = recon.get_rotated_trajectory(seq, k_traj_adc, n_adc, n_trs, 0)
    t_ro = demod.readout_times(t_adc, n_adc, n_trs)

    def recon_fn(k):
        return recon.adjoint_nufft_from_traj(k, kx_full, ky_full, nx, fov)

    _, ksp_raw, _, vendor = extract_raw.extract_kspace(data_fn)
    ksp_raw = np.asarray(ksp_raw)[:, N_SKIP_READOUTS:, :]
    n_samp, n_ro, n_coils = ksp_raw.shape
    if n_ro != n_offsets * n_trs:
        raise ValueError(f'Raw has {n_ro} readouts after skipping {N_SKIP_READOUTS}, expected '
                         f'{n_offsets} x {n_trs} = {n_offsets * n_trs}. Check N_SKIP_READOUTS / data_fn vs seq_fn.')
    ksp_all = ksp_raw.reshape(n_samp, n_offsets, n_trs, n_coils).transpose(1, 0, 2, 3)

    df_res = None
    if DF_OVERRIDE_HZ is not None:
        df_best = float(DF_OVERRIDE_HZ)
    elif DEMOD:
        df_res = demod.find_best_df(ksp_all[m0_idx[0]], t_ro, recon_fn, DF_COARSE_RANGE_HZ, DF_COARSE_STEP_HZ,
                                    DF_FINE_HALFWIDTH_HZ, DF_FINE_STEP_HZ)
        df_best = df_res['best_hz']
        if df_res['at_edge']:
            print('  WARNING: coarse sweep peak at the edge of DF_COARSE_RANGE_HZ: widen the range.')
    else:
        df_best = 0.0
    m0_nodemod = np.abs(recon_fn(ksp_all[m0_idx[0]]))
print(f'Demodulation frequency: {df_best:+.1f} Hz '
      f'({"sweep" if df_res else ("DF_OVERRIDE_HZ" if DF_OVERRIDE_HZ is not None else "off")})')

if df_res:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(df_res['coarse_hz'], df_res['coarse_sharp'], 'o-', ms=3, label='coarse')
    ax.plot(df_res['fine_hz'], df_res['fine_sharp'], '.-', ms=3, label='fine')
    ax.axvline(df_best, color='r', lw=0.8, label=f'used {df_best:+.1f} Hz'); ax.axvline(0, color='0.5', lw=0.6, ls=':')
    ax.set_xlabel('demodulation frequency [Hz]'); ax.set_ylabel('M0 sharpness'); ax.legend(fontsize=8)
    plt.tight_layout(); fig.savefig(os.path.join(out_dir, f'{label}_demod_sweep.png'), dpi=150); plt.show()

# %% Step 2c: Recon every offset at the chosen frequency (cached)
if not cache_ok:
    image_stack = []
    for i in range(n_offsets):
        print(f'  Recon offset {i + 1}/{n_offsets} ({offsets_acq[i]:+.2f} ppm nominal)')
        image_stack.append(recon_fn(demod.demod(ksp_all[i], df_best, t_ro)))
    image_stack = np.array(image_stack)
    np.savez(cache_fn, image_stack=image_stack, m0_nodemod=m0_nodemod, offsets_acq=offsets_acq, data_fn=data_fn,
             demod_key=demod_key, df_best=df_best, df_res=np.array(df_res, dtype=object))
    print(f'Saved recon cache to {cache_fn}')
mag_stack = np.abs(image_stack)
img_m0 = mag_stack[m0_idx].mean(axis=0)

vmax = np.percentile(m0_nodemod, 99.5)
n = n_offsets; ncol = int(np.ceil(np.sqrt(n + 1))); nrow = int(np.ceil((n + 1) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 2.1 * nrow + 0.5), squeeze=False)
for ax in axs.flat:
    ax.axis('off')
axs.flat[0].imshow(m0_nodemod, cmap='gray', vmin=0, vmax=vmax); axs.flat[0].set_title('M0, no demod', fontsize=8)
for ax, i in zip(axs.flat[1:], range(n)):
    ax.imshow(mag_stack[i], cmap='gray', vmin=0, vmax=vmax)
    ax.set_title(f'#{i} {offsets_acq[i]:+.2f} ppm{" M0" if i in m0_idx else ""}', fontsize=8)
fig.suptitle(f'{label}: all offsets, demod {df_best:+.1f} Hz (same grey scale)', fontsize=10)
plt.tight_layout(); fig.savefig(os.path.join(out_dir, f'{label}_montage.png'), dpi=120); plt.show()

# %% Step 3: Frequencies and the true ppm axis
# f0: ZSPEC twix lFrequency, else the IR twix lFrequency, else the vendor default (warned).
# The .seq converted nominal ppm to Hz with its own frequency f0_prog (recovered from the saturation
# pulses); true offset [ppm] = nominal * f0_prog / f0. Check: f0, B0 and the scale factor.
ir_f0 = float(t1c['ir_f0_hz']) if np.isfinite(float(t1c.get('ir_f0_hz', np.nan))) else None
f0_hz, f0_src = session_id.resolve_f0(sid['f0_hz'], ir_f0, 'siemens', second_label='IR twix lFrequency')
b0_t = f0_hz / session_id.GAMMA_HZ_T
f0_prog, prog_note = session_id.programmed_f0_from_seq(seq_fn, offsets_acq[np.abs(offsets_acq) < M0_THRESH_PPM])
scale = f0_prog / f0_hz if f0_prog else 1.0
print(f'  B0 = {b0_t:.4f} T ({f0_src})')
print(f'  .seq offsets: {prog_note}' + (f' -> programmed f0 {f0_prog / 1e6:.4f} MHz ({f0_prog / session_id.GAMMA_HZ_T:.3f} T)'
                                         if f0_prog else ''))
print(f'  true ppm = nominal x {scale:.4f}' + ('' if f0_prog else '  (offsets taken as true ppm)'))

# %% Step 4: Pick vials on the demodulated M0 (same order as the T1 vials, or set VIAL_MAP)
max_r_px = MAX_VIAL_RADIUS_MM * 1e-3 / (fov / nx)
roi_fn = REUSE_ROIS or os.path.join(out_dir, f'{label}_vial_rois.pkl')
if REUSE_ROIS:
    with open(roi_fn, 'rb') as fh:
        res = pickle.load(fh)
    if tuple(res.get('_img_shape', img_m0.shape)) != img_m0.shape:
        raise ValueError(f'ROIs were picked on a {res["_img_shape"]} image; this M0 is {img_m0.shape}.')
    print(f'{len(res["masks"])} vial ROI(s) reused from {roi_fn}')
else:
    res = vial_roi.pick_vials(img_m0, max_r_px, margin=MARGIN_PX,
                              title_prefix=f'{"TEST " if TEST_RUN else ""}session {session}: M0, demod {df_best:+.1f} Hz '
                                           f'(pick in the T1 vial order)')
    keep = {}
    for k, v in res.items():
        try:
            pickle.dumps(v); keep[k] = v
        except Exception:
            pass
    keep['_img_shape'] = img_m0.shape
    with open(roi_fn, 'wb') as fh:
        pickle.dump(keep, fh)
vial_roi.save_roi_overlay(img_m0, res, os.path.join(out_dir, f'{label}_vial_rois.png'))
n_vials = len(res['masks'])
vial_map = list(VIAL_MAP) if VIAL_MAP is not None else list(range(1, n_vials + 1))
if len(vial_map) != n_vials or max(vial_map) > n_t1v:
    raise ValueError(f'{n_vials} Z-spectrum vials, {n_t1v} T1 vials, VIAL_MAP = {VIAL_MAP}: '
                     'pick the same vials in the same order, or set VIAL_MAP.')
print(f'{n_vials} vials; T1 vial for each: {vial_map}')

# %% Step 5: Z-spectra, water shift, AREX per vial
non_m0 = np.setdiff1d(np.arange(n_offsets), m0_idx)
extra_idx, extra_match = [], []
for i in non_m0:
    later = [j for j in non_m0 if j > i and np.isclose(offsets_acq[j], offsets_acq[i])]
    if later:
        extra_idx.append(i); extra_match.append(later[-1])
extra_idx = np.array(extra_idx, dtype=int)
sat_idx = np.setdiff1d(non_m0, extra_idx)
order = sat_idx[np.argsort(offsets_acq[sat_idx])]
offs = offsets_acq[order]                     # nominal ppm, sorted (as in the earlier spectra files)
ppm = offs * scale                            # true ppm
far = np.abs(offs) >= FAR_PPM
if not far.any():
    raise ValueError(f'No offsets with |offset| >= {FAR_PPM} ppm for the far reference.')

m0_mean = np.array([img_m0[m].mean() for m in res['masks']])
img_far = mag_stack[order[far]].mean(axis=0)
ref_img = img_m0 if NORM_REF == 'm0' else img_far
z_mean, z_std = vial_roi.roi_stats(mag_stack[order], res['masks'], ref=ref_img)   # RAW spectra
sig_mean, _ = vial_roi.roi_stats(mag_stack[order], res['masks'])
for e, j in zip(extra_idx, extra_match):     # drift check on repeated offsets
    for i, m in enumerate(res['masks']):
        print(f'Vial {i + 1}, {offsets_acq[e]:+.2f} ppm: Z(scan {e}) = {mag_stack[e][m].mean() / m0_mean[i]:.3f}, '
              f'Z(scan {j}) = {mag_stack[j][m].mean() / m0_mean[i]:.3f}')


def water_shift(x, z, half_width=B0_FIT_HALF_WIDTH):
    """Water frequency [ppm] from a Lorentzian fit of the dip (nan if it fails); same as compare_arex.py."""
    from scipy.optimize import least_squares
    x0 = x[np.argmin(z)]
    sel = np.abs(x - x0) <= half_width
    if sel.sum() < 5:
        return np.nan, f'only {sel.sum()} offsets within +/-{half_width} ppm of the minimum (need 5)'
    xs, zs = x[sel], z[sel]

    def resid(p):
        d, a, g, c0 = p
        return c0 - a * g ** 2 / (g ** 2 + (xs - d) ** 2) - zs
    try:
        r = least_squares(resid, [x0, max(1 - zs.min(), 0.05), 0.4, 1.0],
                          bounds=([x0 - half_width, 0, 0.02, 0.5], [x0 + half_width, 1.5, 3.0, 1.5]))
        return r.x[0], r.x
    except ValueError as err:
        return np.nan, f'fit error: {err}'


xw = np.linspace(*CR_WINDOW, 61)
x_spec = np.linspace(0.5, 5.0, 181)
d0 = np.full(n_vials, np.nan); fitp = [None] * n_vials
z_b0 = np.full_like(z_mean, np.nan); sd_b0 = np.full_like(z_std, np.nan)
arex = np.full(n_vials, np.nan); arex_sd = np.full(n_vials, np.nan); arex_spec = np.full((n_vials, len(x_spec)), np.nan)
r1 = np.array([1e3 / vial_t1[v - 1] for v in vial_map])
for i in range(n_vials):
    sc = 1.0 / z_mean[i][far].mean()                       # AREX normalisation: far offsets = 1
    z, zsd = z_mean[i] * sc, z_std[i] * sc
    d0[i], fitp[i] = water_shift(ppm, z)
    if not np.isfinite(d0[i]):
        print(f'Vial {i + 1}: water fit FAILED ({fitp[i]}): no shift / AREX'); fitp[i] = None; continue
    z_b0[i] = np.interp(ppm + d0[i], ppm, z_mean[i], left=np.nan, right=np.nan)    # water at 0, true ppm
    sd_b0[i] = np.interp(ppm + d0[i], ppm, z_std[i], left=np.nan, right=np.nan)
    zp, zm = np.interp(d0[i] + xw, ppm, z), np.interp(d0[i] - xw, ppm, z)
    sp, sm = np.interp(d0[i] + xw, ppm, zsd), np.interp(d0[i] - xw, ppm, zsd)
    aw = r1[i] * (1 / zp - 1 / zm)
    arex[i] = aw.mean()
    arex_sd[i] = np.sqrt(np.mean((r1[i] * np.sqrt((sp / zp ** 2) ** 2 + (sm / zm ** 2) ** 2)) ** 2))
    arex_spec[i] = r1[i] * (1 / np.interp(d0[i] + x_spec, ppm, z) - 1 / np.interp(d0[i] - x_spec, ppm, z))
print()
for i in range(n_vials):
    print(f'Vial {i + 1} (T1 vial {vial_map[i]}): T1 {vial_t1[vial_map[i] - 1]:.0f} ms | water {d0[i]:+.3f} ppm '
          f'({d0[i] * f0_hz * 1e-6:+.0f} Hz) | AREX {CR_WINDOW[0]}-{CR_WINDOW[1]} ppm {arex[i]:.4f} ± {arex_sd[i]:.4f} s^-1')
if DEMOD and np.any(np.isfinite(d0)):
    print(f'Cross-check: demodulation {df_best:+.1f} Hz = {df_best / f0_hz * 1e6:+.3f} ppm vs mean water shift '
          f'{np.nanmean(d0):+.3f} ppm (compare magnitudes)')

# %% Step 6: Figures
ylim = (0, max(1.05, np.nanmax(z_mean + z_std) * 1.02))
ncol = int(np.ceil(np.sqrt(n_vials))); nrow = int(np.ceil(n_vials / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(max(3.8 * ncol, 6.5), 3.0 * nrow + 0.5), squeeze=False)
for ax in axs.flat[n_vials:]:
    ax.axis('off')
xf = np.linspace(ppm.min(), ppm.max(), 800)
for i, ax in enumerate(axs.flat[:n_vials]):
    ax.plot(ppm, z_mean[i], 'o', color='0.55', ms=2.5, label='raw (true ppm)')
    if fitp[i] is not None:
        d, a, g, c0 = fitp[i]
        win = np.abs(xf - d) <= B0_FIT_HALF_WIDTH + 0.3
        sc = z_mean[i][far].mean()
        ax.plot(xf[win], (c0 - a * g ** 2 / (g ** 2 + (xf[win] - d) ** 2)) * sc, 'k-', lw=0.8, label=f'water {d:+.2f} ppm')
        ax.plot(ppm, z_b0[i], '-', color=res['colors'][i], lw=1, label='water at 0')
    ax.axvspan(*CR_WINDOW, color='0.9', zorder=0); ax.axvline(0, color='0.7', lw=0.5)
    ax.set_title(f'Vial {i + 1}: T1 {vial_t1[vial_map[i] - 1]:.0f} ms, AREX {arex[i]:.3f} s$^{{-1}}$', fontsize=9)
    ax.invert_xaxis(); ax.set_ylim(*ylim); ax.set_xlabel('ppm (true)', fontsize=8); ax.legend(fontsize=6, loc='lower left')
fig.suptitle(f'{label}, session {session}: Z-spectra (norm {NORM_REF}), water fit, Cr window', fontsize=10)
plt.tight_layout(); fig.savefig(os.path.join(out_dir, f'{label}_zspectra.png'), dpi=150); plt.show()

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for i in range(n_vials):
    axs[0].plot(x_spec, arex_spec[i], color=res['colors'][i], lw=1.2, label=f'vial {i + 1}')
axs[0].axvspan(*CR_WINDOW, color='0.88', zorder=0); axs[0].axhline(0, color='0.5', lw=0.8)
axs[0].set_xlim(5, 0.5); axs[0].set_xlabel('ppm (water-referenced)'); axs[0].set_ylabel('AREX [s$^{-1}$]')
axs[0].legend(fontsize=7); axs[0].set_title('AREX spectra', fontsize=9)
axs[1].bar(np.arange(1, n_vials + 1), arex, yerr=arex_sd, capsize=3, color=[res['colors'][i] for i in range(n_vials)])
axs[1].set_xlabel('vial'); axs[1].set_ylabel(f'AREX {CR_WINDOW[0]}-{CR_WINDOW[1]} ppm [s$^{{-1}}$]')
axs[1].set_title('Cr AREX (mean ± pixelwise SD)', fontsize=9)
plt.tight_layout(); fig.savefig(os.path.join(out_dir, f'{label}_arex.png'), dpi=150); plt.show()

# %% Step 7: Export (session .npz, per-vial summary CSV, spectra CSV)
geo = dict(vial_roi.roi_geometry(res))
if 'masks' not in geo:
    geo['masks'] = np.array(res['masks'])
np.savez(spectra_fn,
         # --- identity
         session=session, scanner_serial=sid['serial'], scanner_model=str(sid['model']), session_date=sid['date'],
         run_label=label, test_run=TEST_RUN, created=datetime.datetime.now().isoformat(timespec='seconds'),
         data_fn=data_fn, seq_fn=seq_fn,
         # --- frequencies
         f0_hz=f0_hz, f0_source=f0_src, b0_t=b0_t,
         f0_programmed_hz=np.nan if f0_prog is None else f0_prog, ppm_scale=scale,
         demod=DEMOD, df_hz=df_best,
         df_sweep_hz=np.concatenate([df_res['coarse_hz'], df_res['fine_hz']]) if df_res else np.array([]),
         df_sweep_sharpness=np.concatenate([df_res['coarse_sharp'], df_res['fine_sharp']]) if df_res else np.array([]),
         # --- spectra (compare_arex.py reads offsets_ppm, z_mean, z_std, masks, seq_fn, images_sat)
         norm_ref=NORM_REF,
         offsets_ppm=offs,                        # [n_off] NOMINAL ppm, sorted, M0 + repeats excluded
         offsets_ppm_true=ppm,                    # [n_off] ppm of the actual f0
         z_mean=z_mean, z_std=z_std,              # [n_vials, n_off] RAW (not shifted)
         z_mean_b0corr=z_b0, z_std_b0corr=sd_b0,  # [n_vials, n_off] water moved to 0, on offsets_ppm_true
         signal_mean=sig_mean, m0_mean=m0_mean,
         images_sat=mag_stack[order].astype(np.float32),   # [n_off, ny, nx] magnitude, sorted like offsets_ppm
         img_m0=img_m0, extra_idx=extra_idx, extra_offsets_ppm=offsets_acq[extra_idx],
         # --- per vial results
         water_shift_ppm=d0, water_shift_hz=d0 * f0_hz * 1e-6, b0_fit_half_width_ppm=B0_FIT_HALF_WIDTH,
         vial_map=np.array(vial_map), t1_ms=np.array([vial_t1[v - 1] for v in vial_map]), r1_s=r1,
         t1_cache_dir=os.path.abspath(t1_hit or t1_cache_write),
         arex=arex, arex_sd=arex_sd, arex_window_ppm=np.array(CR_WINDOW), arex_spec=arex_spec, arex_spec_ppm=x_spec,
         **geo)
np.savetxt(os.path.join(out_dir, f'{label}_vial_summary.csv'),
           np.column_stack([np.arange(1, n_vials + 1), vial_map, [vial_t1[v - 1] for v in vial_map], r1, d0,
                            d0 * f0_hz * 1e-6, arex, arex_sd]),
           delimiter=',', comments='',
           header=f'# session {session}, f0 {f0_hz / 1e6:.6f} MHz ({f0_src}), demod {df_best:+.1f} Hz, '
                  f'AREX window {CR_WINDOW} ppm, norm far=1\n'
                  'vial,t1_vial,t1_ms,r1_s,water_shift_ppm,water_shift_hz,arex_s,arex_sd_s',
           fmt=['%d', '%d', '%.2f', '%.5f', '%.4f', '%.1f', '%.6f', '%.6f'])
cols = [offs, ppm] + [a for i in range(n_vials) for a in (z_mean[i], z_std[i], z_b0[i])]
np.savetxt(os.path.join(out_dir, f'{label}_zspectra.csv'), np.column_stack(cols), delimiter=',', comments='',
           header='offset_ppm_nominal,offset_ppm_true,' + ','.join(f'vial{i + 1}_{s}' for i in range(n_vials)
                                                                   for s in ('Z_raw', 'SD', 'Z_b0corr')),
           fmt='%.6f')
print(f'\nSaved session {session} ({"TEST" if TEST_RUN else "campaign"}) to {os.path.realpath(out_dir)}:')
for fn in sorted(os.listdir(out_dir)):
    print('  ', fn)
