#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 15:08:17 2026

@author: jonah
"""
import os
import sys
import copy
from pathlib import Path
import numpy as np
import pypulseq as pp
from pypulseq.convert import convert
from seqeyes import seqeyes
from packaging.version import Version
from utils import vds, spsp, prep_pge2, spsp_exc, grad_resonance

# ========================================== #
# Hardware limits
# This should be adjusted based on real hardware limits AND based on simulated PNS
# Both Siemens (through Seqeyes) and GE (as part of file conversion) run PNS simulations
# Set the max slew rate such that PNS limits are not violated 
# ========================================== #
DESIGN_MAX_GRAD = 30   # mT/m
DESIGN_MAX_SLEW = 78   # mT/m/ms

# Limits used ONLY for the SPSP excitation design (FLAG_SPSP_EXC / FLAG_ADJUST_TE)
# Slew per spsp_exc_mode, the values pge3/spiral_cest.py plays (its D3): GE axes are 119.6 T/m/s
# on the MR750w, so 130 is refused there. Siemens uses the same values for cross-vendor parity.
EXC_MAX_GRAD = 33   # mT/m
EXC_MAX_SLEW_BY_MODE = {'binomial': 110, 'slr': 115}  # mT/m/ms (= T/m/s); was 130 for both

# Siemens 3T
system = pp.opts.Opts(
    max_grad = DESIGN_MAX_GRAD,
    grad_unit = 'mT/m',
    max_slew = DESIGN_MAX_SLEW,
    slew_unit = 'mT/m/ms',
    rf_ringdown_time = 60e-6, 
    rf_dead_time = 100e-6,
    adc_dead_time = 20e-6, 
    adc_raster_time = 10e-6,
    B0 = 2.89 # Wish I'd know this earlier! 
    )

# GE 3T 
system_ge = pp.opts.Opts(
    max_grad = DESIGN_MAX_GRAD,
    grad_unit = 'mT/m',
    max_slew = DESIGN_MAX_SLEW,
    slew_unit = 'mT/m/ms',
    rf_ringdown_time = 60e-6, 
    rf_dead_time = 100e-6,
    adc_dead_time = 20e-6,
    grad_raster_time = 4e-6, # This is important
    adc_raster_time = 2e-6, # This is also important
    rf_raster_time = 2e-6, # Finally, need this
    block_duration_raster = 4e-6,
    B0 = 3.00
    )

# ========================================== #
# Sequence flags
# ========================================== #
# Flags for sequence writing
FLAG_GE = False # Write sequence for GE?
FLAG_SIM = False # Also write a sequence for simulation with BMCTool?

# ZSPEC: when True, ONLY the ZSPEC offsets are written (the offsets_ppm
# loop below is skipped entirely). On Siemens this is ONE combined
# sequence sweeping zspec_offsets_ppm with a recovery delay dropped
# between offsets. On GE this is a SEPARATE .seq file per zspec_offsets_ppm.
FLAG_ZSPEC = False

# Site selection - drives conversion wait params + deployment locations, see prep_pge2.py
SITE = "cb3t" # "site1" or "site2", edit this for your own sites (see prep_pge2_example.py)
FLAG_DEPLOY = True # Also generate/run the pge2 deploy script?

# SPSP pulse flags
FLAG_SPSP = False # Use SPSP pulses?
FLAG_GENERIC = True # If using SPSP pulses, use generic pulse?
FLAG_SPSP_EXC = False # SPSP for excitation with lipid suppression?
FLAG_SPSP_EXC_VERIFY = True # Bloch-sim check of the SPSP excitation (prints report)
FLAG_SPSP_EXC_VERIFY_PLOT = True # Also show the verification plot (independent of FLAG_PLOT)

# Plotting and visualization flags 
FLAG_SEQEYES = True
FLAG_PLOT = False # Also for plotting with GE

# Gradient resonance check: gradient spectrum vs the scanner's forbidden frequencies
#   GE:      lock-out tables in coil_data/ge/<coil>/ (coil from prep_pge2 site config)
#   Siemens: gradient-system .asc in coil_data/siemens/ (SIEMENS_ASC_FILE; None = skip)
# See coil_data/README.md for which files to get.
FLAG_RESONANCE_CHECK = True
SIEMENS_ASC_FILE = None  # e.g. 'MP_GPA_K2309_2250V_951A_AS82.asc' (file name in coil_data/siemens/)
FLAG_RESONANCE_PLOT = False    # Show the spectrum plot (a PNG is always saved next to the .seq)
FLAG_RESONANCE_STRICT = False  # Raise (no conversion/deploy) if the check FAILs

# Other flags
FLAG_TEST_REPORT = False
# Excitation variants (FLAG_SPSP_EXC, FLAG_ADJUST_TE):
#   (False, False) -> sinc (default)
#   (True,  any  ) -> SPSP water excitation with lipid null
#   (False, True ) -> profile-matched reference: ONE copy of the SPSP spatial
#                     sub-pulse (same SLR design, plateau and gradient), so its
#                     slice profile matches the SPSP's, padded with delays so
#                     its RF isocentre, TE (RF centre -> readout start) and total
#                     excitation interval match the SPSP. Isolates the effect of
#                     lipid suppression from slice profile and timing.
FLAG_ADJUST_TE = False

# ==========================================
# Run PyPulseq version check
# ==========================================
# Get Pulseq version
pypulseq_ver = Version(pp.__version__)
pypulseq_base_ver = pypulseq_ver.base_version

# Rotation support is available only in the rotext-enabled 1.5.1 build
USE_ROTATION = False

if FLAG_GE:
    # GE is intentionally strict
    if Version(pypulseq_base_ver) < Version("1.5.0"):
        sys.exit(
            f"GE target requires PyPulseq 1.5.0 with rotext "
            f"(detected: {pp.__version__})."
        )
    if not hasattr(pp, 'make_rotation'):
        sys.exit(
            f"GE target requires the rotext-enabled PyPulseq 1.5.1 fork "
            f"(pp.make_rotation not found; detected pp.__version__="
            f"{pp.__version__}). "
            f"Install: pip install git+https://github.com/mcencini/pypulseq"
        )
    USE_ROTATION = True

    # GE uses the GE-specific hardware limits.
    system = system_ge
    # Import once
    import matlab.engine
    print("Starting MATLAB engine...")
    eng = matlab.engine.start_matlab("-java")
    # Force light mode
    eng.eval("set(groot, 'DefaultFigureColor', [1, 1, 1]);", nargout=0)
    eng.eval("set(groot, 'DefaultAxesColor', [1, 1, 1]);", nargout=0)
    eng.eval("set(groot, 'DefaultAxesXColor', [0, 0, 0]);", nargout=0)
    eng.eval("set(groot, 'DefaultAxesYColor', [0, 0, 0]);", nargout=0)
    eng.eval("set(groot, 'DefaultTextColor', [0, 0, 0]);", nargout=0)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Adding {script_dir} to MATLAB path")
    eng.addpath(script_dir, nargout=0)

else:
    # Siemens supports either:
    #   1.4.2 -> traditional/manual rotation
    #   >=1.5.0 -> rotext rotation
    if pypulseq_base_ver != "1.4.2" and Version(pypulseq_base_ver) < Version("1.5.0"):
        sys.exit(
            f"Siemens target supports PyPulseq 1.4.2 or >=1.5.0 "
            f"(detected: {pp.__version__})."
        )
    if Version(pypulseq_base_ver) >= Version("1.5.0"):
        if not hasattr(pp, 'make_rotation'):
            sys.exit(
                f"Siemens PyPulseq >=1.5.0 requires the rotext-enabled build "
                f"(pp.make_rotation not found; detected pp.__version__="
                f"{pp.__version__}). "
                f"Install: pip install git+https://github.com/mcencini/pypulseq"
            )
        USE_ROTATION = True
    # Siemens always uses Siemens hardware limits.
    system = system
    print(
        f"ALERT: Siemens sequence is being written with "
        f"PyPulseq {pp.__version__}."
    )
    if USE_ROTATION:
        print("         Using rotext gradient rotation.")
    else:
        print("         Using traditional/manual gradient rotation.")
        
# ========================================== #
# Sequence parameters
# ========================================== #
# General parameters
seq_dur = 12 # Total desired duration of the sequence [s]
flip_angle = 12 # [deg]; (12deg based on sim for T1 = 1.3 s, using 16.5deg at CBL)

# CEST parameters
b1p = 1.20 # Saturation pulse peak B1 amplitude [uT]
tp = 36e-3 # Saturation pulse duration [s]
spoil_rise_time = 1e-3 # CEST spoiler gradient rise time [s]
spoil_dur = 6.5e-3 # CEST spoiler gradient duration [s]
spoil_amp = 0.8 * system.max_grad # CEST spoiler gradient amplitude
offsets_ppm = [75.00]
tissue_t1 = 2.4 # Assumed tissue/phantom T1 [s]; used for ZSPEC inter-offset recovery delay

# Readout parameters
fov = 300e-3 # Field of view [m] (try 300 mm for patients, 200 mm for phantom)
nx = 128 # Matrix size
n_interleaves = 12 # Number of spiral interleaves (for "fully" sampled k-space minus VD)
slice_thickness = 8e-3 # Slice thickness [m] (try 8 mm for patients, 10 mm for phantom)
adc_dwell = 10e-6 # Hardcode this to preserve readout bandwidth (BWPP --> SNR)
rf_spoiling_inc = 117 # [deg]

# SPSP excitation parameters (used if FLAG_SPSP_EXC, or as TE reference if FLAG_ADJUST_TE)
spsp_exc_mode = 'binomial' # 'slr' (LS/SLR envelope, plateau-only RF) or 'binomial' (1-2-1, VERSE, ~3.4 ms)
# None -> mode default (see spsp_exc._MODE_DEFAULTS). Explicit values override the mode.
# Binomial TBW 3.0, as pge3 (BINOMIAL_TBW): TBW 3.5 needs >= 130 T/m/s at 8 mm. SLR keeps its 2.0.
spsp_exc_tbw = {'binomial': 3.0, 'slr': None}[spsp_exc_mode] # Spatial sub-pulse TBW (mode defaults: slr 2.0, binomial 3.5)
spsp_exc_n_sub = None # Number of sub-pulses (slr 7, binomial 3)
spsp_exc_fat_ppm = -3.4 # Lipid resonance to null, relative to water [ppm]
spsp_exc_pb_hw = None # Water passband half-width [Hz] (slr 100; binomial 50, verify report only)
spsp_exc_sb_hw = None # Stopband half-width around the lipid null [Hz] (slr 100; binomial 50, report only)
spsp_exc_slice_offset = 0.0 # Slice offset [m]; applied as RF phase modulation, NOT freq_offset

# GE specific parameters
pislquant = 4 if FLAG_GE else 0

# Constants 
gamma_hz = system.gamma * 1e-6
freq = gamma_hz * system.B0

# ========================================== #
# Load maps for tailored SPSP pulses
# ========================================== #
b1_map = '/Volumes/JWW-BIC/Phantom_Zspec/SPSP/Phan_Tom_19810101/study/tfl_b1map/IM-0001-0001.dcm' # Or paste DICOM file path directly
wasabi_seq_filename = 'dicom' # Put 'dicom' here if the map is from a DICOM
mask = None # Keep this
if FLAG_GENERIC: # Don't touch this
    b1_map = np.load('generic_spsp/generic_b1.npy')
    wasabi_seq_filename = 'generic_spsp/generic_b1.seq'
    mask = np.load('generic_spsp/mask.npy')
    
# ========================================== #
# Prepare sequence elements
# ========================================== #
# Calculate raster aligned timing
align_to_raster = lambda t: np.ceil(t / system.grad_raster_time) * system.grad_raster_time
tp = align_to_raster(tp)

# Z-spectrum (ZSPEC) offsets + recovery delay (used only if FLAG_ZSPEC).
_zspec_part0 = np.array([75.00])
_zspec_part1 = np.arange(-10, -5, 1)
_zspec_part2 = np.arange(-5, 5.01, 0.2)
_zspec_part3 = np.arange(6, 10.01, 1)
zspec_offsets_ppm = np.round(np.concatenate((_zspec_part0, _zspec_part1, _zspec_part2, _zspec_part3)), 2)
zspec_recovery_delay_s = align_to_raster(5 * tissue_t1)

# Write dummy excitation
rf_exc, gz_exc, gzr = pp.make_sinc_pulse(
    flip_angle = np.deg2rad(flip_angle), # Based on sim for T1 = 1.3 s
    duration = 1e-3, # [s]
    slice_thickness = slice_thickness,
    apodization = 0.5,
    time_bw_product = 8.0,
    system = system,
    return_gz = True,
    delay = system.rf_dead_time,
    use = 'excitation')
# Keep the sinc slice-select area as the spoiler reference so the spoiler
# is identical with and without the SPSP excitation.
gz_exc_ref_area = gz_exc.area

# SPSP water excitation with an exact lipid null.
# Designed with the EXC_* limits but on this system's rasters (GE 4/2 us).
# Needed either to play it (FLAG_SPSP_EXC) or as the profile/timing reference
# for the TE-matched sub-pulse (FLAG_ADJUST_TE).
te_matched = FLAG_ADJUST_TE and not FLAG_SPSP_EXC
if FLAG_SPSP_EXC or FLAG_ADJUST_TE:
    system_exc = copy.deepcopy(system)
    system_exc.max_grad = convert(from_value=EXC_MAX_GRAD, from_unit='mT/m', gamma=system.gamma)
    system_exc.max_slew = convert(from_value=EXC_MAX_SLEW_BY_MODE[spsp_exc_mode], from_unit='T/m/s', gamma=system.gamma)
    rf_spsp, gz_spsp, spsp_exc_info = spsp_exc.design_spsp_exc(
        system_exc,
        flip_angle = np.deg2rad(flip_angle),
        slice_thickness = slice_thickness,
        tbw = spsp_exc_tbw,
        n_sub = spsp_exc_n_sub,
        fat_ppm = spsp_exc_fat_ppm,
        pb_hw = spsp_exc_pb_hw,
        sb_hw = spsp_exc_sb_hw,
        slice_offset = spsp_exc_slice_offset,
        mode = spsp_exc_mode)
    print(f"SPSP excitation ({spsp_exc_info.mode}, {spsp_exc_info.n_sub} sub-pulses, TBW {spsp_exc_info.tbw:.1f}): T_s {spsp_exc_info.T_s*1e3:.3f} ms, "
          f"lipid null at {spsp_exc_info.f_fat:.1f} Hz, "
          f"block {spsp_exc_info.block_duration*1e3:.2f} ms, "
          f"RF centre {spsp_exc_info.rf_center*1e3:.3f} ms from block start, "
          f"peak B1 {spsp_exc_info.peak_b1_uT:.2f} uT")

if FLAG_SPSP_EXC:
    # Replace the sinc. The slice refocus is built into gz_exc, so there is
    # no separate gzr.
    rf_exc, gz_exc = rf_spsp, gz_spsp
    gzr = None
    if FLAG_SPSP_EXC_VERIFY:
        spsp_exc.verify_spsp(rf_exc, gz_exc, spsp_exc_info,
                             dt=system.rf_raster_time, plot=FLAG_SPSP_EXC_VERIFY_PLOT)
        if FLAG_SPSP_EXC_VERIFY_PLOT:
            import matplotlib.pyplot as plt
            plt.show()  # verify_spsp builds the figure but never shows it
elif te_matched:
    # Replace the sinc with one copy of the SPSP spatial sub-pulse at the full
    # flip angle, so the slice profile matches the SPSP's (no lipid null).
    # Plateau-only dzrf sub-pulse with the same TBW and area as the SPSP lobe
    # (no VERSE needed for a single pulse), built with the design limits.
    # slr: plateau = SPSP plateau; binomial: plateau = SPSP lobe duration.
    rf_exc, gz_exc, gzr = spsp_exc.design_matched_subpulse(
        system,
        flip_angle = np.deg2rad(flip_angle),
        slice_thickness = slice_thickness,
        spsp_info = spsp_exc_info,
        slice_offset = spsp_exc_slice_offset)
    print(f"Matched sub-pulse ({spsp_exc_info.mode}): TBW {spsp_exc_info.tbw:.2f}, "
          f"plateau {gz_exc.flat_time*1e3:.3f} ms @ "
          f"{gz_exc.amplitude/system.gamma*1e3:.2f} mT/m, "
          f"peak B1 {np.max(np.abs(rf_exc.signal))/system.gamma*1e6:.2f} uT")
gzr_duration = pp.calc_duration(gzr) if gzr is not None else 0.0

# ========================================== #
# TE matching of the matched sub-pulse to the SPSP (FLAG_ADJUST_TE, non-SPSP only)
#   Pre-delay:  aligns the sub-pulse RF isocentre with the SPSP isocentre
#               (same sat -> excitation gap)
#   Post-delay: aligns RF centre -> readout start (TE)
#   Net: excitation interval == SPSP block duration, so TR and n_trs
#        are identical between the two variants.
# Both delays are folded into existing blocks (rf/gz delays, and a delay
# object inside the gzr block) so block count / TRID segments are unchanged.
# ========================================== #
te_pre_delay = 0.0
te_post_delay = 0.0
if te_matched:
    rt = system.grad_raster_time
    sinc_center = rf_exc.delay + pp.calc_rf_center(rf_exc)[0]
    sinc_te = pp.calc_duration(rf_exc, gz_exc) - sinc_center + gzr_duration
    spsp_te = spsp_exc_info.block_duration - spsp_exc_info.rf_center

    te_pre_delay = np.round((spsp_exc_info.rf_center - sinc_center) / rt) * rt
    te_post_delay = np.round((spsp_te - sinc_te) / rt) * rt
    if te_pre_delay < 0 or te_post_delay < 0:
        raise ValueError(
            f"TE match needs non-negative padding (pre {te_pre_delay*1e3:.3f} ms, "
            f"post {te_post_delay*1e3:.3f} ms); the SPSP is shorter than the sub-pulse on one side.")

    # Shift the whole sub-pulse (RF + slice select) later within its own block
    rf_exc.delay = np.round((rf_exc.delay + te_pre_delay) / system.rf_raster_time) * system.rf_raster_time
    gz_exc.delay = np.round((gz_exc.delay + te_pre_delay) / rt) * rt
    # Stretch the refocus block after the sub-pulse
    gzr_duration = np.round((gzr_duration + te_post_delay) / rt) * rt

    te_new = (pp.calc_duration(rf_exc, gz_exc)
              - (rf_exc.delay + pp.calc_rf_center(rf_exc)[0]) + gzr_duration)
    exc_total = pp.calc_duration(rf_exc, gz_exc) + gzr_duration
    print(f"TE match: pre {te_pre_delay*1e3:.3f} ms, post {te_post_delay*1e3:.3f} ms | "
          f"TE sub-pulse {te_new*1e3:.3f} ms vs SPSP {spsp_te*1e3:.3f} ms "
          f"(residual {(te_new - spsp_te)*1e6:.1f} us) | "
          f"exc interval {exc_total*1e3:.3f} ms vs SPSP {spsp_exc_info.block_duration*1e3:.3f} ms")

# Refocus block delay (pads the gzr block to gzr_duration when TE matching)
gzr_pad = pp.make_delay(gzr_duration) if gzr is not None else None

# Spiral parameters
resolution = fov / nx
max_kspace_radius = 0.5 / (resolution)
sampling_period = system.grad_raster_time
fov_coefficients = [fov, -1/4 * fov]

# ========================================== #
# Rotation design margin (readout AND rewinder)
# ========================================== #
SPIRAL_DESIGN_MARGIN_DIVISOR = np.sqrt(2)
system_rotation_design = copy.deepcopy(system)
system_rotation_design.max_slew = system.max_slew / SPIRAL_DESIGN_MARGIN_DIVISOR
print(f"Rotation design slew target: {1/SPIRAL_DESIGN_MARGIN_DIVISOR*100:.1f}% of hardware max_slew "
      f"(divisor={SPIRAL_DESIGN_MARGIN_DIVISOR}, applied to readout AND rewinder)")

# Write spiral
(k, g, s, timing, r, theta) = vds.variable_density_spiral_trajectory(
        system=system_rotation_design,
        sampling_period=sampling_period,
        n_interleaves=n_interleaves,
        fov_coefficients=fov_coefficients,
        max_kspace_radius=max_kspace_radius
    )

# Number of samples in the gradient waveform
num_grad_samples = np.shape(g)[0]

# Calculate ADC
active_grad_time = num_grad_samples * system.grad_raster_time
sampling_time = active_grad_time - 2 * system.adc_dead_time
max_samples = int(np.floor(sampling_time / adc_dwell))
adc_total_samples = max_samples - (max_samples % 4)
assert adc_total_samples <= 8192, 'ADC samples exceed maximum value of 8192.'
adc = pp.make_adc(num_samples=adc_total_samples, dwell=adc_dwell, delay=system.adc_dead_time, system=system)
print(f'ADC Samples: {adc_total_samples}')
# Special "dummy" ADC for simulation
if FLAG_SIM:
    adc_sim = pp.make_adc(num_samples=1, dwell=system.adc_raster_time, delay=system.adc_dead_time, system=system)
    
# Unrotated reference gradients
gx_ro_ref = pp.make_arbitrary_grad(channel='x', waveform=np.real(g), first=0, delay=adc.delay, system=system)
gy_ro_ref = pp.make_arbitrary_grad(channel='y', waveform=np.imag(g), first=0, delay=adc.delay, system=system)

gx_rew_ref, *_ = pp.make_extended_trapezoid_area(
    area=-gx_ro_ref.area, channel='x', grad_start=gx_ro_ref.last, grad_end=0, system=system_rotation_design)
gy_rew_ref, *_ = pp.make_extended_trapezoid_area(
    area=-gy_ro_ref.area, channel='y', grad_start=gy_ro_ref.last, grad_end=0, system=system_rotation_design)

# ========================================== #
# Echo time: RF isocentre -> k-space centre
# The spiral is centre-out, so k = 0 where the readout gradient starts, i.e.
# gx_ro_ref.delay (= adc.delay) into the readout block. Block durations are
# rounded up to the block raster, as they are in the written sequence.
# ========================================== #
_block_raster = system.block_duration_raster
_round_block = lambda t: np.ceil(np.round(t / _block_raster, 6)) * _block_raster
exc_block_duration = _round_block(pp.calc_duration(rf_exc, gz_exc))
if FLAG_SPSP_EXC:
    exc_rf_center = spsp_exc_info.rf_center                  # designed isocentre, from block start
else:
    exc_rf_center = rf_exc.delay + pp.calc_rf_center(rf_exc)[0]
refocus_block_duration = _round_block(gzr_duration) if gzr is not None else 0.0
te = exc_block_duration - exc_rf_center + refocus_block_duration + gx_ro_ref.delay
print(f"TE (RF centre -> k-space centre): {te * 1e3:.3f} ms "
      f"[excitation block {exc_block_duration * 1e3:.3f} ms, RF centre at {exc_rf_center * 1e3:.3f} ms, "
      f"refocus {refocus_block_duration * 1e3:.3f} ms, readout gradient delay {gx_ro_ref.delay * 1e6:.0f} us]")

# Write spoiler
n_cycles = 4
spoil_area = n_cycles / slice_thickness - gz_exc_ref_area / 2

gz_spoil = pp.make_trapezoid(channel='z', area=spoil_area, system=system_rotation_design)
    
# Placeholder saturation pulses
if FLAG_SPSP:
    spsp_objects = spsp.calc_spsp(b1_map, wasabi_seq_filename, tp, system, mask)
    spsp_grad_x = spsp_objects['full_gx']
    spsp_grad_y = spsp_objects['full_gy']
    spsp_rf_shape = spsp_objects['full_rf']
    
placeholder_offset = offsets_ppm[0] * freq
flip_calib_duration = spsp_objects['achieved_duration'] if FLAG_SPSP else tp
sat_pulse = pp.make_gauss_pulse(flip_angle=np.pi, 
                                duration=flip_calib_duration, 
                                time_bw_product=0.2,
                                apodization=0.5, 
                                delay=100e-6, 
                                freq_offset=placeholder_offset,
                                system=system,
                                use='preparation')
target_peak_hz = b1p * gamma_hz
current_peak_hz = np.max(np.abs(sat_pulse.signal))
sat_pulse.signal *= (target_peak_hz / current_peak_hz)
dt = system.rf_raster_time
total_flip_angle = np.abs(np.sum(sat_pulse.signal)) * dt * 2 * np.pi
if FLAG_SPSP:
    spsp_pulse = pp.make_arbitrary_rf(spsp_rf_shape, 
                                      flip_angle=total_flip_angle, 
                                      dwell=system.rf_raster_time,
                                      delay=system.rf_dead_time,
                                      freq_offset=placeholder_offset,
                                      system=system,
                                      use='preparation')
    
# CEST spoilers
gx_spoil_cest, gy_spoil_cest, gz_spoil_cest = [
    pp.make_trapezoid(channel=c, system=system, amplitude=spoil_amp,
                      duration=spoil_dur, rise_time=spoil_rise_time)
    for c in ["x", "y", "z"]
]
    
# ========================================== #
# Calculate number of TRs
# ========================================== #
# CEST prep
# SPSP saturation block: tailored -> RF + x/y gradients; generic -> RF only (no gradients)
if FLAG_SPSP:
    sat_block = (spsp_pulse,) if FLAG_GENERIC else (spsp_pulse, spsp_grad_x, spsp_grad_y)
else:
    sat_block = (sat_pulse,)
prep_duration = pp.calc_duration(*sat_block) + pp.calc_duration(gx_spoil_cest, gy_spoil_cest, gz_spoil_cest)
print(f"CEST Prep Duration: {prep_duration * 1000:.2f} ms")
# Excitation (includes TE-matching padding, if any)
exc_duration = pp.calc_duration(rf_exc, gz_exc) + gzr_duration
print(f"Excitation Duration: {exc_duration * 1000:.2f} ms")
# Readout (+ rewinder/spoiler)
readout_duration = pp.calc_duration(gx_ro_ref, gy_ro_ref)
print(f"Readout Duration: {readout_duration * 1000:.2f} ms")
max_rewinder_duration = max(pp.calc_duration(gx_rew_ref), pp.calc_duration(gy_rew_ref),
                             pp.calc_duration(gz_spoil))
print(f"Rewinder Duration: {max_rewinder_duration * 1000:.2f} ms")
# Total TR
tr = prep_duration + exc_duration + readout_duration + max_rewinder_duration
tr = align_to_raster(tr)
n_trs = int(np.floor(seq_dur / tr))
print(f"Total TR: {tr * 1000:.2f} ms")
print(f"TE: {te * 1000:.3f} ms")
print(f"Number of TRs: {n_trs}")
golden_angle = np.pi * (3 - np.sqrt(5))
angles = np.mod(np.arange(n_trs) * golden_angle, 2 * np.pi)

# ========================================== #
# Build sequence
# ========================================== #
# Define labels for GE once (it's easy here!)
calib_label = pp.make_label('TRID', 'SET', 1)
prep_label = pp.make_label('TRID', 'SET', 2)
exc_label = pp.make_label('TRID', 'SET', 3)
ro_label = pp.make_label('TRID', 'SET', 4)

output_dir = 'sequences/ge' if FLAG_GE else 'sequences/siemens'
sim_output_dir = 'sequences/sim'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(sim_output_dir, exist_ok=True)

deploy_batch_tasks = []  


def write_offset_tr_train(seqs, seq_scan, offset_ppm, pislquant):
    """
    Appends one continuous golden-angle TR train (n_trs TRs, using the
    module-level `angles`) at `offset_ppm` to every sequence in `seqs`.

    `seq_scan` must be the entry of `seqs` that gets the real spiral
    readout; any other entries in `seqs` are treated as the BMCSim
    simulation sequence and get a dummy ADC instead. Reuses the sat pulse,
    spiral gradients, spoilers, and labels set up above at module scope.

    Called once per discrete offset (offsets_ppm) to build a whole
    standalone sequence, once per offset inside the combined Siemens ZSPEC
    sequence (with a labeled recovery delay dropped in between calls), and
    once per offset to build each standalone GE ZSPEC sequence.
    """
    offsets_hz = offset_ppm * freq
    sat_pulse.freq_offset = offsets_hz
    if FLAG_SPSP:
        spsp_pulse.freq_offset = offsets_hz

    rf_phase = 0
    rf_inc = 0
    
    # Receive gain calibration for GE systems only
    for _ in range(pislquant):
        rf_exc.phase_offset = rf_phase / 180 * np.pi
        adc.phase_offset = rf_phase / 180 * np.pi

        for seq in seqs:
            seq.add_block(rf_exc, gz_exc, calib_label)
            if seq is seq_scan:
                if gzr is not None:
                    seq.add_block(gzr, gzr_pad)
                seq.add_block(gx_ro_ref, gy_ro_ref, adc)
                seq.add_block(gx_rew_ref, gy_rew_ref, gz_spoil)
            else:
                if gzr_duration > 0:
                    seq.add_block(pp.make_delay(gzr_duration))
                seq.add_block(adc_sim)
                dummy_delay = readout_duration - pp.calc_duration(adc_sim)
                seq.add_block(pp.make_delay(dummy_delay))
                seq.add_block(pp.make_delay(max_rewinder_duration))

        rf_inc = divmod(rf_inc + rf_spoiling_inc, 360.0)[1]
        rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]

    # Real TRs
    for n in range(n_trs):
        theta = angles[n]
        rf_exc.phase_offset = rf_phase / 180 * np.pi
        adc.phase_offset = rf_phase / 180 * np.pi

        if not USE_ROTATION:
            c, s = np.cos(theta), np.sin(theta)
            gxw = np.real(g) * c - np.imag(g) * s
            gyw = np.real(g) * s + np.imag(g) * c

            gx_ro = pp.make_arbitrary_grad(channel='x', waveform=gxw, first=0, delay=adc.delay, system=system)
            gy_ro = pp.make_arbitrary_grad(channel='y', waveform=gyw, first=0, delay=adc.delay, system=system)

            gx_rew, *_ = pp.make_extended_trapezoid_area(
                area=-gx_ro.area, channel='x', grad_start=gx_ro.last, grad_end=0, system=system)
            gy_rew, *_ = pp.make_extended_trapezoid_area(
                area=-gy_ro.area, channel='y', grad_start=gy_ro.last, grad_end=0, system=system)

            rewinder_duration_n = max(pp.calc_duration(gx_rew), pp.calc_duration(gy_rew),
                                       pp.calc_duration(gz_spoil))
            pad = max_rewinder_duration - rewinder_duration_n
            pad = np.ceil(pad / system.grad_raster_time) * system.grad_raster_time if pad > 0 else 0

        for seq in seqs:
            # Sat pulse + CEST spoiler
            seq.add_block(*sat_block, prep_label)
            seq.add_block(gx_spoil_cest, gy_spoil_cest, gz_spoil_cest)

            # Excitation
            seq.add_block(rf_exc, gz_exc, exc_label)
            if seq is seq_scan:
                if gzr is not None:
                    seq.add_block(gzr, gzr_pad)
                # Real spiral readout
                # 1.5.1 with rotation extension
                if USE_ROTATION:
                    rot = pp.make_rotation(theta)
                    seq.add_block(rot, gx_ro_ref, gy_ro_ref, adc, ro_label)
                    seq.add_block(rot, gx_rew_ref, gy_rew_ref, gz_spoil)
                # 1.4.2 without rotation extension
                else:
                    seq.add_block(gx_ro, gy_ro, adc, ro_label)
                    seq.add_block(gx_rew, gy_rew, gz_spoil)
                    if pad > 0:
                        seq.add_block(pp.make_delay(pad))
            else:
                # Match the scan timing: the scan plays gzr (+ TE pad) before the readout
                if gzr_duration > 0:
                    seq.add_block(pp.make_delay(gzr_duration))
                seq.add_block(adc_sim)
                dummy_delay = readout_duration - pp.calc_duration(adc_sim)
                seq.add_block(pp.make_delay(dummy_delay))
                seq.add_block(gz_spoil)
                pad_sim = max_rewinder_duration - pp.calc_duration(gz_spoil)
                if pad_sim > 0:
                    seq.add_block(pp.make_delay(pad_sim))

        # Increment RF spoiling phase
        rf_inc = divmod(rf_inc + rf_spoiling_inc, 360.0)[1]
        rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]


def convert_and_queue_for_ge(seq_filename, description):
    """
    Runs the .seq -> .pge2 conversion (if FLAG_GE) and, if FLAG_DEPLOY,
    queues the sequence into the shared `deploy_batch_tasks` list so
    offsets_ppm sequences AND ZSPEC sequence(s) all land in the same
    deploy_batch.sh / pulseq_scans.list at the end of the script.
    """
    if not FLAG_GE:
        return

    # SPSP is designed to the EXC_* limits; everything else to DESIGN_*
    check_grad = system_exc.max_grad if FLAG_SPSP_EXC else system.max_grad
    check_slew = system_exc.max_slew if FLAG_SPSP_EXC else system.max_slew

    system_dict = {
        "maxGrad": float(check_grad),
        "maxSlew": float(check_slew),
        "gamma": float(system.gamma),

        # Timing
        "gradRasterTime": float(system.grad_raster_time),
        "rfRasterTime": float(system.rf_raster_time),
        "adcRasterTime": float(system.adc_raster_time),

        # Dead/ringdown times
        "rfDeadTime": float(system.rf_dead_time),
        "rfRingdownTime": float(system.rf_ringdown_time),
        "adcDeadTime": float(system.adc_dead_time),

        "blockDurationRaster": float(system.block_duration_raster),
    }

    wait_params = prep_pge2.get_conversion_wait_params(SITE)
    psd_rf_wait = wait_params['psdRfWait'] if wait_params['psdRfWait'] is not None else []
    psd_grd_wait = wait_params['psdGrdWait'] if wait_params['psdGrdWait'] is not None else []
    coil = wait_params['coil'] if wait_params['coil'] is not None else []

    eng.convert_pge2(
        str(seq_filename), system_dict, pislquant, False,
        psd_rf_wait, psd_grd_wait, coil,
        nargout=0,
    )
    # Python handles the input safely in your 
    if FLAG_PLOT:
        input("Press Enter in this Python console to close the MATLAB plot and continue...")
    # Force the engine to close the open figure
    eng.eval("close(gcf);", nargout=0)

    if FLAG_DEPLOY:
        deploy_batch_tasks.append({
            "seq_path": Path(seq_filename),
            "description": description,
        })


def set_exc_definitions(seq_scan):
    """Record the excitation type (and SPSP design / TE matching) in the .seq definitions."""
    if FLAG_SPSP_EXC:
        exc_pulse = 'spsp_fatnull'
    elif te_matched:
        exc_pulse = 'slr_subpulse'
    else:
        exc_pulse = 'sinc'
    seq_scan.set_definition('ExcPulse', exc_pulse)
    if FLAG_SPSP_EXC or te_matched:
        seq_scan.set_definition('ExcMode', spsp_exc_info.mode)
    if te_matched:
        seq_scan.set_definition('ExcTBW', float(spsp_exc_info.tbw))
    if FLAG_SPSP_EXC:
        seq_scan.set_definition('ExcRFCenter', float(spsp_exc_info.rf_center))
        seq_scan.set_definition('ExcSubPulsePeriod', float(spsp_exc_info.T_s))
        seq_scan.set_definition('ExcNSub', int(spsp_exc_info.n_sub))
        seq_scan.set_definition('ExcTBW', float(spsp_exc_info.tbw))
        seq_scan.set_definition('ExcFatNull_Hz', float(spsp_exc_info.f_fat))
    seq_scan.set_definition('ExcTEMatched', int(te_matched))
    if te_matched:
        seq_scan.set_definition('ExcTEPreDelay', float(te_pre_delay))
        seq_scan.set_definition('ExcTEPostDelay', float(te_post_delay))


def run_resonance_check(seq_scan, seq_name, time_range=None):
    """
    Check seq_scan's gradient spectrum against the scanner's forbidden
    frequencies (utils/grad_resonance.py). GE: coil from the prep_pge2 site
    config; Siemens: SIEMENS_ASC_FILE. Prints a per-band report, saves
    <seq_name>_resonance.png next to the .seq and records the result in the
    .seq definitions. Raises if FLAG_RESONANCE_STRICT and it FAILs.
    """
    coil_root = Path(__file__).resolve().parent / 'coil_data'
    if FLAG_GE:
        coil = prep_pge2.get_conversion_wait_params(SITE)['coil']
        if coil is None:
            print(f'[{seq_name}] Resonance check skipped: no coil set for site {SITE} in prep_pge2.')
            return None
        kwargs = dict(coil=coil, coil_data_dir=coil_root / 'ge')
    else:
        if SIEMENS_ASC_FILE is None:
            print(f'[{seq_name}] Resonance check skipped: SIEMENS_ASC_FILE not set.')
            return None
        kwargs = dict(asc_file=coil_root / 'siemens' / SIEMENS_ASC_FILE)

    rep = grad_resonance.check_and_report(
        seq_scan, **kwargs,
        time_range=time_range,
        plot=FLAG_RESONANCE_PLOT,
        save_plot=f'{output_dir}/{seq_name}_resonance.png',
    )
    seq_scan.set_definition('ResonanceCheck', f'{rep.coil}:{rep.worst}')
    if FLAG_RESONANCE_STRICT and not rep.passed:
        raise RuntimeError(f'[{seq_name}] Gradient resonance check FAILED for {rep.vendor} '
                           f'{rep.coil.upper()} (FLAG_RESONANCE_STRICT).')
    return rep


def build_and_save_single_offset_seq(seq_name, offset_ppm):
    """
    Shared helper: given a seq_name and a single offset_ppm, builds a fresh
    seq_scan (+ optional seq_sim), writes one full TR train at that offset,
    checks timing, sets definitions, writes the .seq file(s), plots/seqeyes
    if requested, and converts+queues for GE deploy. Returns seq_filename.

    Used by both the regular offsets_ppm loop and the GE ZSPEC-per-offset
    branch, since they now do exactly the same thing at the sequence level.
    """
    seq_scan = pp.Sequence(system=system)
    seqs = [seq_scan]
    if FLAG_SIM:
        seq_sim = pp.Sequence(system=system)
        seqs.append(seq_sim)

    write_offset_tr_train(seqs, seq_scan, offset_ppm, pislquant)

    for seq in seqs:
        ok, error_report = seq.check_timing()
        tag = 'seq_scan' if seq is seq_scan else 'seq_sim'
        if ok:
            print(f'[{seq_name} / {tag}] Timing check passed successfully!')
            if FLAG_TEST_REPORT:
                print(seq.test_report())
        else:
            print(f'[{seq_name} / {tag}] Timing check FAILED! Error listing follows:')
            [print(e) for e in error_report]

    if FLAG_RESONANCE_CHECK:
        run_resonance_check(seq_scan, seq_name)

    seq_scan.set_definition('Name', seq_name)
    seq_scan.set_definition('FOV', [fov, fov, slice_thickness])
    seq_scan.set_definition('Offset_ppm', float(offset_ppm))
    seq_scan.set_definition('N_TRs', n_trs)
    seq_scan.set_definition('TR', tr)
    seq_scan.set_definition('TE', float(te))     # RF isocentre -> k-space centre (spiral start) [s]
    seq_scan.set_definition('Nx', nx)
    seq_scan.set_definition('FlipAngle', flip_angle)
    set_exc_definitions(seq_scan)
    seq_scan.set_definition('MaxAdcSegmentLength', adc_total_samples)
    seq_scan.set_definition('pislquant', pislquant)
    seq_scan.set_definition('RotationAngles_rad', [float(a) for a in angles])

    seq_filename = f'{output_dir}/{seq_name}.seq'
    seq_scan.write(seq_filename)

    if FLAG_SIM:
        seq_sim.set_definition('Name', seq_name)
        offsets_expanded = np.full(n_trs, float(offset_ppm))
        seq_sim.set_definition('offsets_ppm', offsets_expanded)
        seq_sim.set_definition('num_meas', n_trs)
        seq_sim_filename = f'{sim_output_dir}/{seq_name}.seq'
        seq_sim.write(seq_sim_filename)

    if FLAG_SEQEYES:
        seqeyes(seq_filename)

    if FLAG_PLOT:
        seq_scan.plot()

    return seq_filename


pulse_type = 'gauss' if not FLAG_SPSP else 'spsp'
scanner = '' if not FLAG_GE else '_ge'
_binom = '_binom' if (FLAG_SPSP_EXC or te_matched) and spsp_exc_info.mode == 'binomial' else ''
if FLAG_SPSP_EXC:
    exc_tag = f'_spspexc{_binom}'
elif te_matched:
    exc_tag = '_slr_tematch' if not _binom else '_binom_tematch'
else:
    exc_tag = ''

if not FLAG_ZSPEC:
    # ========================================== #
    # Regular mode: one standalone sequence per offsets_ppm entry
    # ========================================== #
    for offset_idx, offset_ppm in enumerate(offsets_ppm):
        offset_str = str(offset_ppm).replace('.', 'p')
        seq_name = f'continuous_spiral_{pulse_type}_{offset_str}_ppm{exc_tag}{scanner}'

        seq_filename = build_and_save_single_offset_seq(seq_name, offset_ppm)

        # ========================================== #
        # Conversion for GE (.seq to .pge2) + batch deploy queueing
        # ========================================== #
        convert_and_queue_for_ge(seq_filename, f"{offset_ppm} ppm")

elif FLAG_GE:
    # ========================================== #
    # ZSPEC on GE: ignore offsets_ppm entirely. Write ONE standalone
    # sequence PER zspec_offsets_ppm entry (same structure as the regular
    # loop above, just driven by zspec_offsets_ppm), each converted and
    # queued for deploy individually.
    # ========================================== #
    for zidx, offset_ppm in enumerate(zspec_offsets_ppm):
        offset_str = str(offset_ppm).replace('.', 'p')
        seq_name = f'continuous_spiral_zspec_{pulse_type}_{offset_str}_ppm{exc_tag}{scanner}'

        seq_filename = build_and_save_single_offset_seq(seq_name, offset_ppm)

        convert_and_queue_for_ge(seq_filename, f"zspec {offset_ppm} ppm")

else:
    # ========================================== #
    # ZSPEC on Siemens: ignore offsets_ppm entirely. ONE combined sequence
    # sweeping zspec_offsets_ppm, with a labeled recovery delay dropped
    # between offset segments.
    # ========================================== #
    seq_scan = pp.Sequence(system=system)
    seqs = [seq_scan]
    if FLAG_SIM:
        seq_sim = pp.Sequence(system=system)
        seqs.append(seq_sim)

    for zidx, offset_ppm in enumerate(zspec_offsets_ppm):
        write_offset_tr_train(seqs, seq_scan, offset_ppm, pislquant)

        is_last_offset = (zidx == len(zspec_offsets_ppm) - 1)
        if not is_last_offset:
            for seq in seqs:
                seq.add_block(pp.make_delay(zspec_recovery_delay_s))

    seq_name = f'continuous_spiral_zspec_{pulse_type}{exc_tag}{scanner}'

    for seq in seqs:
        ok, error_report = seq.check_timing()
        tag = 'seq_scan' if seq is seq_scan else 'seq_sim'
        if ok:
            print(f'[{seq_name} / {tag}] Timing check passed successfully!')
            if FLAG_TEST_REPORT:
                print(seq.test_report())
        else:
            print(f'[{seq_name} / {tag}] Timing check FAILED! Error listing follows:')
            [print(e) for e in error_report]

    if FLAG_RESONANCE_CHECK:
        # Every offset plays the same gradients: check the first TR train only
        run_resonance_check(seq_scan, seq_name, time_range=[0, (pislquant + n_trs) * tr])

    seq_scan.set_definition('Name', seq_name)
    seq_scan.set_definition('FOV', [fov, fov, slice_thickness])
    seq_scan.set_definition('Offsets_ppm', [float(o) for o in zspec_offsets_ppm])
    seq_scan.set_definition('N_TRs_per_offset', n_trs)
    seq_scan.set_definition('TR', tr)
    seq_scan.set_definition('TE', float(te))     # RF isocentre -> k-space centre (spiral start) [s]
    seq_scan.set_definition('Nx', nx)
    seq_scan.set_definition('FlipAngle', flip_angle)
    set_exc_definitions(seq_scan)
    seq_scan.set_definition('RecoveryDelay', float(zspec_recovery_delay_s))
    seq_scan.set_definition('MaxAdcSegmentLength', adc_total_samples)
    seq_scan.set_definition('RotationAngles_rad', [float(a) for a in angles])

    seq_filename = f'{output_dir}/{seq_name}.seq'
    seq_scan.write(seq_filename)

    if FLAG_SIM:
        seq_sim.set_definition('Name', seq_name)
        offsets_expanded = np.repeat(zspec_offsets_ppm.astype(float), n_trs)
        seq_sim.set_definition('offsets_ppm', offsets_expanded)
        seq_sim.set_definition('num_meas', n_trs * len(zspec_offsets_ppm))
        seq_sim_filename = f'{sim_output_dir}/{seq_name}.seq'
        seq_sim.write(seq_sim_filename)

    if FLAG_SEQEYES:
        seqeyes(seq_filename)

    if FLAG_PLOT:
        seq_scan.plot()

    convert_and_queue_for_ge(seq_filename, "zspec")

# ========================================== #
# Write ONE deploy script for all sequences generated above
# ========================================== #
if FLAG_DEPLOY and deploy_batch_tasks:
    deploy_script_path = Path(f'{output_dir}/deploy_batch.sh')
    prep_pge2.prep_pge2_batch(
        deploy_batch_tasks,
        site=SITE,
        output_script_path=deploy_script_path,
    )
    print(f'[deploy] Generated deploy script for {len(deploy_batch_tasks)} sequence(s): {deploy_script_path}')
    print(f'[deploy] Run it manually to push to the {SITE} scanner: bash {deploy_script_path}')