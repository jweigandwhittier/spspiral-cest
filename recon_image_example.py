#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 15:12:26 2026
@author: jonah
"""
import numpy as np
from utils import extract_raw

#%% Step 1: Reconstruct image
from utils import recon

data_fn = '/Volumes/JWW-BIC/meas_MID00045_FID63085_pulseq_test_gauss.dat'
seq_fn = '/Volumes/JWW-BIC/continuous_spiral_gauss_75p0_ppm.seq'

_, ksp, _, vendor = extract_raw.extract_kspace(data_fn)

seq = extract_raw.load_seq(seq_fn)
k_traj_adc, _, _, _, t_adc = seq.calculate_kspace(trajectory_delay=0e-6)

# Get nominal matrix size
nx = seq.definitions['Nx']
fov = seq.definitions['FOV'][0]

# TR bookkeeping
n_trs = int(seq.definitions['N_TRs'])
n_adc = int(seq.definitions['MaxAdcSegmentLength'])
n_extra = 0 if vendor == 'ge' else 0  
# pislquant = int(seq.definitions.get('pislquant', 0))
pislquant = 0
n_burnin = 0

main_start = n_extra + pislquant
ksp_main = ksp[:, main_start : main_start + n_trs, :]
ksp_burnin = ksp_main[:, n_burnin:, :]

# Rotated trajectory for ALL n_trs main TRs (handles calibration offset
# internally; does NOT know about n_burnin -- sliced separately below)
kx_full_all, ky_full_all = recon.get_rotated_trajectory(seq, k_traj_adc, n_adc, n_trs, pislquant)
kx_full = kx_full_all[n_burnin:]
ky_full = ky_full_all[n_burnin:]

image = recon.adjoint_nufft_from_traj(ksp_burnin, kx_full, ky_full, nx, fov)

#%% Step 2: Show image
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.imshow(image, cmap='gray')
ax.axis('off')

#%% Step 3: Fine off-resonance sweep (no delay), cropped
import numpy as np
import matplotlib.pyplot as plt

# Trajectory and timing are independent of df -- compute once
k, _, _, _, t = seq.calculate_kspace(trajectory_delay=0.0)
kx_a, ky_a = recon.get_rotated_trajectory(seq, k, n_adc, n_trs, pislquant)
kx_d, ky_d = kx_a[n_burnin:], ky_a[n_burnin:]

t = t.reshape(-1, n_adc)[main_start : main_start + n_trs]
t = (t - t[:, :1])[n_burnin:]                           # (n_trs - n_burnin, n_adc)

def recon_df(df):
    k_demod = ksp_burnin * np.exp(-2j * np.pi * df * t).T[:, :, None]   # (n_adc, n_trs, 1)
    return recon.adjoint_nufft_from_traj(k_demod, kx_d, ky_d, nx, fov)

def center_crop(img, size):
    ny, nx_ = img.shape
    size = int(min(size, ny, nx_))            # never larger than the image
    y0, x0 = (ny - size) // 2, (nx_ - size) // 2
    return img[y0:y0 + size, x0:x0 + size]

crop = int(nx) // 2                              # middle half; 64 px for a 128 matrix

dfs = np.arange(0, 151, 10)                # Hz; 16 values -> 4x4 grid
n_side = int(np.ceil(np.sqrt(len(dfs))))

fig, axs = plt.subplots(n_side, n_side, figsize=(3 * n_side, 3 * n_side))
for ax, f in zip(axs.flat, dfs):
    ax.imshow(center_crop(np.abs(recon_df(f)), crop), cmap='gray')
    ax.set_title(f'{f:+.0f} Hz', fontsize=9)
for ax in axs.flat:
    ax.axis('off')
plt.tight_layout()
plt.show()
