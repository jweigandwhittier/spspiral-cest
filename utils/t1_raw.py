#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inversion-recovery T1 from Siemens raw data (TWIX), as in recon_t1_series.py.

The reconstruction and fitting functions are those of recon_t1_series.py, unchanged
(R=2 GRAPPA with ACS substitution, readout-OS crop, SoS magnitude, phase-sensitive
signed IR series referenced to the longest TI, signed fit S = a - b exp(-TI/T1)).
Added: ti_ms_from_twix() and base_resolution_from_twix(), so TI and matrix size come
from each file's header instead of a hand-kept list.
"""
import os
import re
import sys
import numpy as np
from scipy.optimize import curve_fit
from skimage.filters import threshold_otsu
import twixtools

from utils.session_id import twix_header_texts

try:
    import pygrappa
    HAS_PYGRAPPA = True
except ImportError as err:
    HAS_PYGRAPPA = False
    print(f"WARNING: could not import pygrappa ({err!r})")
    print(f"         Python: {sys.executable}")
    print("         Falling back to line interpolation (expect R=2 aliasing).")


# --------------------------------------------------------------------------- header
def ti_ms_from_twix(dat_fn):
    """Inversion time [ms] from the image scan's header (alTI[0], in us); else 'TI<n>' in the file name."""
    try:
        txt = twix_header_texts(dat_fn)[-1]
        m = re.search(r'alTI\[0\]\s*=\s*(\d+)', txt)
        if m:
            return float(m.group(1)) / 1e3
    except Exception:
        pass
    m = re.search(r'TI(\d+(?:\.\d+)?)', os.path.basename(dat_fn))
    return float(m.group(1)) if m else None


def base_resolution_from_twix(dat_fn):
    """sKSpace.lBaseResolution of the image scan, or None."""
    try:
        txt = twix_header_texts(dat_fn)[-1]
        m = re.search(r'sKSpace\.lBaseResolution\s*=\s*(\d+)', txt)
        return int(m.group(1)) if m else None
    except Exception:
        return None


# --------------------------------------------------------------------------- recon_t1_series.py (unchanged)
def load_and_sort_twix(filename, full_matrix_size=64):
    twix_data = twixtools.read_twix(filename, parse_pmu=False)
    mdbs = twix_data[-1]['mdb']
    
    first_scan = next(mdb for mdb in mdbs if mdb.is_image_scan())
    n_coils, n_readout = first_scan.data.shape
    
    kspace_sub = np.zeros((full_matrix_size, n_coils, n_readout), dtype=np.complex128)
    acs_dict = {}
    lines_mapped = 0
    
    for mdb in mdbs:
        # Capture ALL calibration lines by their spatial row index (cLin)
        if mdb.is_flag_set('PATREFSCAN') or mdb.is_flag_set('PATREFANDIMASCAN'):
            acs_dict[mdb.cLin] = mdb.data.astype(np.complex128)
            
        if mdb.is_image_scan():
            line_idx = mdb.cLin
            if line_idx < full_matrix_size:
                kspace_sub[line_idx, :, :] = mdb.data.astype(np.complex128)
                lines_mapped += 1
                
    if acs_dict:
        sorted_acs_indices = sorted(acs_dict.keys())
        calib_data = np.array([acs_dict[idx] for idx in sorted_acs_indices], dtype=np.complex128)
    else:
        calib_data = None
        
    return kspace_sub, calib_data, acs_dict


def reconstruct_grappa(kspace_sub, calib_data, acs_dict):
    print("\n--- 2. Parallel Imaging (GRAPPA) Synthesis ---")
    if HAS_PYGRAPPA and calib_data is not None and len(calib_data) > 4:
        print("Running pygrappa.cgrappa with tuned (3, 3) kernel and low regularization...")
        # 1. TUNE KERNEL: Use (3, 3) kernel and lower lamda to prevent overfitting on 26 lines
        kspace_recon = pygrappa.cgrappa(
            kspace=kspace_sub,
            calib=calib_data,
            kernel_size=(3, 3),  # Swapped from (5, 5) for tighter fit
            lamda=0.0001,        # Swapped from 0.01
            coil_axis=1
        )
        
        # 2. ACS DATA SUBSTITUTION
        # Overwrite the synthesized center lines with true measured ground-truth data
        print(f"Executing Data Substitution: Inserting {len(acs_dict)} measured ACS lines into k-space center...")
        for idx, true_data in acs_dict.items():
            if idx < kspace_recon.shape[0]:
                kspace_recon[idx, :, :] = true_data
                
    else:
        print("Falling back to 1D linear interpolation across un-sampled lines...")
        kspace_recon = kspace_sub.copy()
        for i in range(1, kspace_recon.shape[0] - 1, 2):
            kspace_recon[i] = 0.5 * (kspace_recon[i - 1] + kspace_recon[i + 1])
            
    return kspace_recon


def perform_fft_and_crop(kspace_recon, target_resolution=64):
    """
    Applies 2D Inverse FFT across Phase Encode and Readout axes, then removes
    Readout Oversampling by cropping the central spatial pixels.
    """
    print("\n--- 3. 2D Inverse FFT & Readout OS Removal ---")
    img_coils_oversampled = np.fft.fftshift(
        np.fft.ifft2(
            np.fft.ifftshift(kspace_recon, axes=(0, 2)), 
            axes=(0, 2)
        ), 
        axes=(0, 2)
    )
    print(f"Oversampled Image Shape  : {img_coils_oversampled.shape}")
    
    current_readout = img_coils_oversampled.shape[2]
    crop_start = (current_readout - target_resolution) // 2
    crop_end = crop_start + target_resolution
    
    img_coils_cropped = img_coils_oversampled[:, :, crop_start:crop_end]
    print(f"Cropped Image Shape      : {img_coils_cropped.shape} [Y, Coils, X]")
    
    return img_coils_cropped


def combine_coils(img_coils):
    """
    Combines multi-channel coil arrays using Sum-of-Squares (SoS).
    Returns both magnitude SoS and the complex array (for Phase-Sensitive IR).
    """
    print("\n--- 4. Coil Combination ---")
    img_sos = np.sqrt(np.sum(np.abs(img_coils)**2, axis=1))
    print(f"Final Image Shape        : {img_sos.shape} [Y, X]")
    return img_sos, img_coils


def restore_signed_t1_series(img_coils_series, ti_list, ref_idx=None):
    """
    Phase-sensitive IR: use the coil images at the reference TI (default: longest,
    fully recovered) as complex sensitivities, combine every TI against them and
    keep the real part, so inverted magnetization stays negative.
    img_coils_series: [n_TI, Y, Coils, X] -> returns ([n_TI, Y, X], ref_idx)
    """
    ti_arr = np.array(ti_list)
    if ref_idx is None:
        ref_idx = int(np.argmax(ti_arr))

    sens = img_coils_series[ref_idx]
    sens_power = np.sum(np.abs(sens) ** 2, axis=1)
    sens_power_safe = np.where(sens_power < 1e-9, 1e-9, sens_power)

    n_ti = img_coils_series.shape[0]
    signed = np.zeros((n_ti,) + sens_power.shape, dtype=np.float64)
    for t in range(n_ti):
        combined = np.sum(np.conj(sens) * img_coils_series[t], axis=1) / sens_power_safe
        signed[t] = np.real(combined)
    return signed, ref_idx


def ir_signed_model(ti, a, b, t1):
    return a - b * np.exp(-ti / t1)


def _fit_ir(tis, signal, max_t1=5000.0, maxfev=2000):
    """Signed IR fit. Returns (popt [a, b, T1], T1 standard error) or (None, nan) on failure."""
    a_guess = signal[np.argmax(tis)]
    p0 = [a_guess, 2.0 * a_guess, 1000.0]
    bounds = ([-np.inf, 0.0, 1.0], [np.inf, np.inf, max_t1])
    try:
        popt, pcov = curve_fit(ir_signed_model, tis, signal, p0=p0, bounds=bounds, maxfev=maxfev)
        t1_se = float(np.sqrt(pcov[2, 2])) if np.isfinite(pcov[2, 2]) else np.nan
        return popt, t1_se
    except (RuntimeError, ValueError):
        return None, np.nan


def calculate_t1_map(signed_series, mag_series, inversion_times, max_t1=5000.0):
    """
    Voxelwise signed-IR T1 fit inside an Otsu mask of the mean magnitude.
    signed_series, mag_series: [n_TI, Y, X]. Returns (t1_map [Y, X] in ms, mask).
    """
    print("\n--- Voxel-by-Voxel T1 Mapping (signed IR) ---")
    mean_mag = mag_series.mean(axis=0)
    mask = mean_mag > threshold_otsu(mean_mag)
    tis = np.asarray(inversion_times, dtype=np.float64)

    t1_map = np.zeros(mean_mag.shape, dtype=np.float32)
    for r, c in zip(*np.nonzero(mask)):
        popt, _ = _fit_ir(tis, signed_series[:, r, c].astype(np.float64), max_t1=max_t1, maxfev=1000)
        if popt is not None:
            t1_map[r, c] = popt[2]
    print(f"Mapped {np.count_nonzero(t1_map)} / {mask.sum()} masked voxels.")
    return t1_map, mask


def batch_reconstruct_t1_series(data_dir, file_list, ti_list, target_res=64):
    """
    Loops through the specified TWIX files and reconstructs each inversion time.
    Returns magnitude [n_TIs, Y, X] and complex coil images [n_TIs, Y, Coils, X].
    """
    n_times = len(file_list)
    all_mag_images = None
    all_complex_images = None
    
    print(f"Starting batch reconstruction of {n_times} datasets...")
    print("--------------------------------------------------")
    
    for idx, (filename, ti) in enumerate(zip(file_list, ti_list)):
        full_path = os.path.join(data_dir, filename)
        print(f"\n[{idx + 1}/{n_times}] Processing: {filename} (TI = {ti} ms)")
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Target raw file not found at: {full_path}")
            
        kspace_sub, calib_data, acs_dict = load_and_sort_twix(full_path, full_matrix_size=target_res)
        kspace_recon = reconstruct_grappa(kspace_sub, calib_data, acs_dict)
        img_coils = perform_fft_and_crop(kspace_recon, target_resolution=target_res)
        img_mag, img_complex = combine_coils(img_coils)
        img_mag = np.fliplr(np.rot90(img_mag, k=1))
        img_complex = np.flip(np.rot90(img_complex, k=1, axes=(0, 2)), axis=2)
        
        if all_mag_images is None:  # allocate on the first file so the coil count comes from the data
            all_mag_images = np.zeros((n_times,) + img_mag.shape)
            all_complex_images = np.zeros((n_times,) + img_complex.shape, dtype=np.complex128)
        all_mag_images[idx] = img_mag
        all_complex_images[idx] = img_complex
        
    print("\n--------------------------------------------------")
    print("All reconstructions complete!")
    return all_mag_images, all_complex_images
