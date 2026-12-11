#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-vendor MOLLI (bSSFP, inversion recovery) for Siemens and GE (pge2).

Rewrite of OpenMOLLI (Gaspar et al., MRM 2024) in the spspiral-cest layout:
scanners defined at the top, one script writes either vendor's .seq, and on
GE the same convert_pge2.m / prep_pge2 conversion + deploy path is used as
continuous_spiral.py (same SITE configs, pge<N> state and deploy scripts).

Design choices for a fair GE vs Siemens comparison
--------------------------------------------------
* ECG-triggered (FLAG_TRIGGER): every heartbeat, rest beats included, starts
  with a physio1 trigger block, and all in-beat timing (inversion, readout)
  is measured from the trigger. FLAG_TRIGGER = False instead plays a fixed
  simulated RR, e.g. if an interpreter does not honour trigger events.
* Every block duration is computed for BOTH scanners' rasters and padded to
  the larger value on a common 20 us grid, so TR, TE, TI and all fills are
  identical whichever vendor the file is written for.
* TE = TR/2 exactly (symmetric RF and readout blocks).
* TI = inversion pulse centre -> k-space centre (ky = 0 echo) of each image.
  Within one heartbeat the TI is exact ('TIFirst', per inversion). Later
  images add whole RR intervals, which depend on the heart rate when
  triggered: the .seq stores 'BeatsAfterInversion' per image, and 'TI'
  assuming the nominal RR. Fit with TI = TIFirst + sum of the logged RRs.
  A TI that cannot be reached raises instead of being changed.
* Hyperbolic secant inversion from pp.make_adiabatic_pulse, sampled on each
  scanner's own RF raster.
* GE only: pislquant receive-gain calibration TRs at the start, then
  pre_delay. Siemens gets the same pre_delay, without the calibration TRs.

@author: jonah
"""
import os
import sys
from pathlib import Path
import numpy as np
import pypulseq as pp
from packaging.version import Version
from utils import prep_pge2

# ========================================== #
# Hardware limits (design limits, used for BOTH vendors)
# ========================================== #
DESIGN_MAX_GRAD = 30   # mT/m
DESIGN_MAX_SLEW = 78   # mT/m/ms

# Siemens 3T
system_siemens = pp.opts.Opts(
    max_grad = DESIGN_MAX_GRAD,
    grad_unit = 'mT/m',
    max_slew = DESIGN_MAX_SLEW,
    slew_unit = 'mT/m/ms',
    rf_ringdown_time = 60e-6,
    rf_dead_time = 100e-6,
    adc_dead_time = 20e-6,
    adc_raster_time = 10e-6,
    B0 = 2.89,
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
    grad_raster_time = 4e-6,
    adc_raster_time = 2e-6,
    rf_raster_time = 2e-6,
    block_duration_raster = 4e-6,
    B0 = 3.00,
    )

# Common timing grid: multiple of every raster above (10 us and 4 us)
GRID = 20e-6

# ========================================== #
# Flags
# ========================================== #
FLAG_GE = True            # Write sequence for GE?
FLAG_TRIGGER = True        # ECG trigger each heartbeat? False -> fixed simulated RR
SITE = "cb3t"              # Site for conversion wait params + deployment (see prep_pge2.py)
FLAG_DEPLOY = True         # Also generate the pge2 deploy script (GE only)?
FLAG_SEQEYES = False
FLAG_PLOT = False
FLAG_TEST_REPORT = False

# ========================================== #
# Sequence parameters
# ========================================== #
# MOLLI scheme: images per inversion, rest heartbeats between inversions -> 5(3)3
n_images_per_inv = [5, 3]
n_rest_beats = [3]
ti_first = None            # TI of the first inversion [s]; None -> minimum attainable
ti_increment = 80e-3       # TI increment between inversions [s] (Messroghli 2007)
rr = 1.0                   # Nominal RR [s]: fixed RR if not triggered, else used for 'TI' and the fit check
rr_min = 0.8               # Shortest RR to expect [s] (triggered): each beat's events must end before it
trigger_delay = 0.5        # R-wave (trigger) -> k-space centre of each image [s]
trig_dur = 100e-6          # Trigger block duration [s]
pre_delay = 5.0            # Rest before the first heartbeat [s] (after GE calibration)

# bSSFP readout
fov = 300e-3               # [m]
nx = 128
ny = 128
slice_thickness = 8e-3     # [m]
flip_angle = 35            # [deg]
rf_dur = 500e-6            # [s]
rf_tbw = 1.5
rf_apodization = 0.5
adc_dwell = 10e-6          # [s]
n_startup = 11             # Linear flip-angle ramp-up pulses (no ADC)
pe_order = 'linear'        # 'linear' or 'centric'

# Inversion (hyperbolic secant, same parameters as OpenMOLLI)
inv_beta = 674.1917339     # [rad/s]
inv_mu = 5.01
inv_dur = 10.24e-3         # [s]
inv_adiabaticity = 4       # -> ~11.3 uT peak; check against the GE b1_max in convert_pge2.m
inv_spoil_area = 3000      # Spoiler after inversion [1/m]

# Spoiler after each image; amplitude cycles to avoid refocusing between images
crusher_area = 4 / slice_thickness        # [1/m]
crusher_scales = [1.0, 0.8, 0.65, 0.9, 0.7, 0.85, 0.75, 0.95]

pislquant = 4 if FLAG_GE else 0

# ========================================== #
# PyPulseq version check (no rotation extension needed here)
# ========================================== #
pypulseq_base_ver = Version(pp.__version__).base_version
if FLAG_GE and Version(pypulseq_base_ver) < Version("1.5.0"):
    sys.exit(f"GE target requires PyPulseq >= 1.5.0 (detected: {pp.__version__}).")
if not FLAG_GE and Version(pypulseq_base_ver) < Version("1.4.2"):
    sys.exit(f"Siemens target requires PyPulseq >= 1.4.2 (detected: {pp.__version__}).")

system = system_ge if FLAG_GE else system_siemens
systems = {'siemens': system_siemens, 'ge': system_ge}

if FLAG_GE:
    import matlab.engine
    print("Starting MATLAB engine...")
    eng = matlab.engine.start_matlab("-java")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    eng.addpath(script_dir, nargout=0)


def on_grid(t):
    """Round a duration/time UP to the common grid."""
    return np.ceil(np.round(t / GRID, 6)) * GRID


def round_grid(t):
    """Round a time to the NEAREST point of the common grid."""
    return np.round(t / GRID) * GRID


# ========================================== #
# Common block durations (max over both scanners, on the common grid)
# ========================================== #
dk = 1 / fov
gz_amp = rf_tbw / rf_dur / slice_thickness                 # [Hz/m]
gx_flat_time = nx * adc_dwell
gx_amp = nx * dk / gx_flat_time                            # [Hz/m]
assert on_grid(gx_flat_time) == gx_flat_time, 'nx * adc_dwell must sit on the 20 us grid'
assert on_grid(rf_dur) == rf_dur, 'rf_dur must sit on the 20 us grid'


def ramp(sys_, amp):
    return np.ceil(np.abs(amp) / sys_.max_slew / sys_.grad_raster_time) * sys_.grad_raster_time


# Ramp times: slice-select (also covers RF dead time / ringdown) and readout (covers ADC dead time)
R_ss = on_grid(max(max(ramp(s, gz_amp), s.rf_dead_time, s.rf_ringdown_time) for s in systems.values()))
R_ro = on_grid(max(max(ramp(s, gx_amp), s.adc_dead_time) for s in systems.values()))

D1 = 2 * R_ss + rf_dur                                     # RF block
D3 = 2 * R_ro + gx_flat_time                               # readout block
gz_ss_area = gz_amp * (rf_dur + R_ss)                      # trapezoid area (flat + 2 half-ramps)
gx_ro_area = gx_amp * (gx_flat_time + R_ro)
gy_max_area = (ny / 2) * dk

# Prephaser/rewinder block: x prephaser, max phase encode, z rephaser
D2 = on_grid(max(
    pp.calc_duration(pp.make_trapezoid(channel=c, area=a, system=s))
    for s in systems.values()
    for c, a in (('x', gx_ro_area / 2), ('y', gy_max_area), ('z', gz_ss_area / 2))))

tr = D1 + 2 * D2 + D3
te = tr / 2                                                # RF and readout blocks are symmetric

# Inversion + spoiler
D_inv = on_grid(max(
    pp.calc_duration(pp.make_adiabatic_pulse('hypsec', beta=inv_beta, mu=inv_mu, duration=inv_dur,
                                             adiabaticity=inv_adiabaticity, delay=s.rf_dead_time,
                                             system=s))
    for s in systems.values()))
D_inv_sp = on_grid(max(pp.calc_duration(pp.make_trapezoid('z', area=inv_spoil_area, system=s))
                       for s in systems.values()))
D_crush = on_grid(max(pp.calc_duration(pp.make_trapezoid('z', area=crusher_area, system=s))
                      for s in systems.values()))

# ========================================== #
# Events for the active scanner (fixed common durations)
# ========================================== #
rf = pp.make_sinc_pulse(flip_angle=np.deg2rad(flip_angle), duration=rf_dur, time_bw_product=rf_tbw,
                        apodization=rf_apodization, delay=R_ss, system=system, use='excitation')
gz_ss = pp.make_trapezoid('z', amplitude=gz_amp, flat_time=rf_dur, rise_time=R_ss, system=system)

gx = pp.make_trapezoid('x', amplitude=gx_amp, flat_time=gx_flat_time, rise_time=R_ro, system=system)
adc = pp.make_adc(num_samples=nx, duration=gx_flat_time, delay=R_ro, system=system)

gx_pre = pp.make_trapezoid('x', area=-gx.area / 2, duration=D2, system=system)
gz_reph = pp.make_trapezoid('z', area=-gz_ss.area / 2, duration=D2, system=system)
gy_base = pp.make_trapezoid('y', area=gy_max_area, duration=D2, system=system)

rf_inv = pp.make_adiabatic_pulse('hypsec', beta=inv_beta, mu=inv_mu, duration=inv_dur,
                                 adiabaticity=inv_adiabaticity, delay=system.rf_dead_time,
                                 system=system)
c_inv = rf_inv.delay + pp.calc_rf_center(rf_inv)[0]       # inversion centre from block start
gz_inv_sp = pp.make_trapezoid('z', area=inv_spoil_area, duration=D_inv_sp, system=system)
gz_crush = pp.make_trapezoid('z', area=crusher_area, duration=D_crush, system=system)

# Sanity: the symmetric design really gives TE = TR/2
assert abs((D1 - (rf.delay + pp.calc_rf_center(rf)[0])) + D2 + D3 / 2 - te) < 1e-9

# Phase-encode order (ky index -Ny/2 .. Ny/2-1) and position of ky = 0
ky_lin = np.arange(-ny // 2, ny // 2)
if pe_order == 'linear':
    ky_order = ky_lin
elif pe_order == 'centric':
    ky_order = np.array(sorted(ky_lin, key=lambda k: (abs(k), k)))
else:
    raise ValueError(f"pe_order must be 'linear' or 'centric', got {pe_order!r}")
kc = int(np.flatnonzero(ky_order == 0)[0])

# ========================================== #
# Timing within a heartbeat
# ========================================== #
t_center = (n_startup + kc) * tr + te                      # readout start -> ky = 0 echo
acq_window = (n_startup + ny) * tr
t_ro = round_grid(trigger_delay - t_center)                # readout start within the heartbeat
t_kc = t_ro + t_center                                     # actual k-space centre within the heartbeat
ti_min = t_center + (D_inv - c_inv) + D_inv_sp
if ti_first is None:
    ti_first = ti_min

n_inv = len(n_images_per_inv)
assert len(n_rest_beats) == n_inv - 1, 'n_rest_beats needs one entry per gap between inversions'
if t_ro < 0:
    raise ValueError(f'trigger_delay {trigger_delay*1e3:.0f} ms is shorter than readout start -> '
                     f'k-space centre ({t_center*1e3:.1f} ms)')
rr_fit = rr_min if FLAG_TRIGGER else rr
if t_ro + acq_window + D_crush > rr_fit:
    raise ValueError(f'Image does not fit in the heartbeat: ends at '
                     f'{(t_ro + acq_window + D_crush)*1e3:.1f} ms > RR {rr_fit*1e3:.0f} ms')
t_beat_first = on_grid(trig_dur) if FLAG_TRIGGER else 0.0    # earliest event after the beat start

# Inversion block start within the heartbeat of each inversion's first image
t_inv_start = []
for j in range(n_inv):
    ti_target = ti_first + j * ti_increment
    if ti_target < ti_min - 1e-9:
        raise ValueError(f'TI {ti_target*1e3:.1f} ms < minimum attainable {ti_min*1e3:.1f} ms')
    t0 = round_grid(t_kc - ti_target - c_inv)
    if t0 < t_beat_first:
        raise ValueError(f'TI {ti_target*1e3:.1f} ms does not fit before the first image: '
                         f'increase trigger_delay')
    t_inv_start.append(t0)

# ========================================== #
# Labels (GE segments)
# ========================================== #
calib_label = pp.make_label('TRID', 'SET', 1)
inv_label = pp.make_label('TRID', 'SET', 2)
startup_label = pp.make_label('TRID', 'SET', 3)
image_label = pp.make_label('TRID', 'SET', 4)
crush_label = pp.make_label('TRID', 'SET', 5)
fill_label = pp.make_label('TRID', 'SET', 6)
trig_label = pp.make_label('TRID', 'SET', 7)
trig = pp.make_trigger('physio1', duration=on_grid(trig_dur), system=system)

# ========================================== #
# Sequence building
# ========================================== #
seq = pp.Sequence(system=system)
state = {'t': 0.0, 'n_rf': 0}                              # elapsed time, RF counter (bSSFP phase cycling)


def add_fill(t_target):
    """Pad with a delay block up to absolute time t_target. The ONLY place delays are made."""
    d = round_grid(t_target - state['t'])
    if d < -1e-9:
        raise ValueError(f'Timeline overlap: {-d*1e3:.3f} ms')
    if d > 0:
        seq.add_block(pp.make_delay(d), fill_label)
        state['t'] += d


def add_bssfp_tr(ky, flip_scale, label, with_adc):
    """One balanced TR: [RF + gz] [x/y/z prephase] [readout (+ADC)] [x/y/z rewind]."""
    phase = 0.0 if state['n_rf'] % 2 == 0 else np.pi
    state['n_rf'] += 1
    rf_n = pp.make_sinc_pulse(flip_angle=np.deg2rad(flip_angle) * flip_scale, duration=rf_dur,
                              time_bw_product=rf_tbw, apodization=rf_apodization, delay=R_ss,
                              phase_offset=phase, system=system, use='excitation')
    pe = ky / (ny / 2)
    seq.add_block(rf_n, gz_ss, label)
    seq.add_block(gx_pre, pp.scale_grad(gy_base, pe), gz_reph)
    if with_adc:
        adc.phase_offset = phase
        seq.add_block(gx, adc)
    else:
        seq.add_block(gx)
    seq.add_block(gx_pre, pp.scale_grad(gy_base, -pe), gz_reph)
    state['t'] += tr


def add_image(i_img):
    """Ramp-up + full readout + crusher, starting at the current time."""
    state['n_rf'] = 0
    for n in range(1, n_startup + 1):
        add_bssfp_tr(0, n / n_startup, startup_label, with_adc=False)
    for ky in ky_order:
        add_bssfp_tr(ky, 1.0, image_label, with_adc=True)
    seq.add_block(pp.scale_grad(gz_crush, crusher_scales[i_img % len(crusher_scales)]), crush_label)
    state['t'] += D_crush


# GE receive-gain calibration (centre line, full flip), then rest
if pislquant > 0:
    state['n_rf'] = 0
    for _ in range(pislquant):
        add_bssfp_tr(0, 1.0, calib_label, with_adc=True)
add_fill(state['t'] + pre_delay)
t_beat0 = state['t']


def start_beat(beat):
    """Start a heartbeat; returns its reference time (the trigger = R-wave, or the fixed-RR start)."""
    if FLAG_TRIGGER:
        t_ref = state['t']
        seq.add_block(trig, trig_label)
        state['t'] += on_grid(trig_dur)
        return t_ref
    t_ref = t_beat0 + beat * rr
    add_fill(t_ref)
    return t_ref


beat = 0
ti_first_actual, ti_nominal, image_inv, beats_after_inv = [], [], [], []
i_img = 0
for j in range(n_inv):
    if j > 0:
        for _ in range(n_rest_beats[j - 1]):     # rest beats: trigger (or fixed RR) only
            start_beat(beat)
            beat += 1
    for n in range(n_images_per_inv[j]):
        t_ref = start_beat(beat)
        if n == 0:
            # Inversion, in the heartbeat of this inversion's first image
            add_fill(t_ref + t_inv_start[j])
            seq.add_block(rf_inv, inv_label)
            seq.add_block(gz_inv_sp)
            state['t'] += D_inv + D_inv_sp
            ti_first_actual.append(t_kc - (t_inv_start[j] + c_inv))
        add_fill(t_ref + t_ro)
        add_image(i_img)
        ti_nominal.append(ti_first_actual[j] + n * rr)
        image_inv.append(j)
        beats_after_inv.append(n)
        i_img += 1
        beat += 1

# ========================================== #
# Report, check, write
# ========================================== #
scheme = str(n_images_per_inv[0]) + ''.join(
    f'({r}){n}' for r, n in zip(n_rest_beats, n_images_per_inv[1:]))
print(f'MOLLI {scheme}, {pe_order}, {"GE" if FLAG_GE else "Siemens"} (B0 {system.B0:.2f} T)')
print(f'TR {tr*1e3:.3f} ms, TE {te*1e3:.3f} ms, acquisition window {acq_window*1e3:.1f} ms')
print(f'Readout start {t_ro*1e3:.2f} ms, k-space centre {t_kc*1e3:.2f} ms into the heartbeat (RR {rr*1e3:.0f} ms)')
print(f'Minimum TI {ti_min*1e3:.2f} ms')
print(f'{"ECG-triggered (physio1)" if FLAG_TRIGGER else f"Fixed RR {rr*1e3:.0f} ms"}, '
      f'trigger delay (R-wave -> k-space centre) {t_kc*1e3:.2f} ms')
print('TI first image per inversion [ms]: ' + ', '.join(f'{t*1e3:.2f}' for t in ti_first_actual))
print(f'TI at nominal RR {rr*1e3:.0f} ms [ms] (acquisition order): '
      + ', '.join(f'{t*1e3:.1f}' for t in ti_nominal))
print(f'Inversion peak B1 {np.max(np.abs(rf_inv.signal)) / system.gamma * 1e6:.2f} uT')
print(f'Total duration {state["t"]:.2f} s' + (' (block durations only; each trigger waits for the R-wave)'
                                               if FLAG_TRIGGER else ''))

assert abs(seq.duration()[0] - state['t']) < 1e-6, 'timeline bookkeeping is off'

ok, error_report = seq.check_timing()
if ok:
    print('Timing check passed successfully!')
    if FLAG_TEST_REPORT:
        print(seq.test_report())
else:
    print('Timing check FAILED! Error listing follows:')
    [print(e) for e in error_report]

scanner = '_ge' if FLAG_GE else ''
seq_name = f'openmolli_{scheme.replace("(", "_").replace(")", "_")}_{pe_order}{scanner}'
seq.set_definition('Name', seq_name)
seq.set_definition('FOV', [fov, fov, slice_thickness])
seq.set_definition('Nx', nx)
seq.set_definition('Ny', ny)
seq.set_definition('TR', tr)
seq.set_definition('TE', te)
seq.set_definition('FlipAngle', flip_angle)
seq.set_definition('B0', float(system.B0))
seq.set_definition('Scheme', scheme)
seq.set_definition('PEOrder', pe_order)
seq.set_definition('KyOrder', [int(k) for k in ky_order])
seq.set_definition('NStartup', n_startup)
seq.set_definition('Triggered', int(FLAG_TRIGGER))
seq.set_definition('RR', rr)                                            # nominal RR [s]
seq.set_definition('TriggerDelay', float(t_kc))                         # R-wave -> ky = 0 echo [s]
seq.set_definition('TIFirst', [float(t) for t in ti_first_actual])      # per inversion, exact
seq.set_definition('BeatsAfterInversion', [int(n) for n in beats_after_inv])
seq.set_definition('TI', [float(t) for t in ti_nominal])                # assumes nominal RR
seq.set_definition('InversionIndex', [int(j) for j in image_inv])
seq.set_definition('InvPulse', f'hypsec beta={inv_beta} mu={inv_mu} dur={inv_dur} adiab={inv_adiabaticity}')
seq.set_definition('pislquant', pislquant)

output_dir = 'sequences/ge' if FLAG_GE else 'sequences/siemens'
os.makedirs(output_dir, exist_ok=True)
seq_filename = f'{output_dir}/{seq_name}.seq'
seq.write(seq_filename)
print(f'Wrote {seq_filename}')

if FLAG_SEQEYES:
    from seqeyes import seqeyes
    seqeyes(seq_filename)
if FLAG_PLOT:
    seq.plot()

# ========================================== #
# GE: convert + deploy (same path as continuous_spiral.py)
# ========================================== #
if FLAG_GE:
    system_dict = {
        "maxGrad": float(system.max_grad),
        "maxSlew": float(system.max_slew),
        "gamma": float(system.gamma),
        "gradRasterTime": float(system.grad_raster_time),
        "rfRasterTime": float(system.rf_raster_time),
        "adcRasterTime": float(system.adc_raster_time),
        "rfDeadTime": float(system.rf_dead_time),
        "rfRingdownTime": float(system.rf_ringdown_time),
        "adcDeadTime": float(system.adc_dead_time),
        "blockDurationRaster": float(system.block_duration_raster),
    }
    wait_params = prep_pge2.get_conversion_wait_params(SITE)
    psd_rf_wait = wait_params['psdRfWait'] if wait_params['psdRfWait'] is not None else []
    psd_grd_wait = wait_params['psdGrdWait'] if wait_params['psdGrdWait'] is not None else []
    coil = wait_params['coil'] if wait_params['coil'] is not None else []
    eng.convert_pge2(str(seq_filename), system_dict, pislquant, FLAG_PLOT,
                     psd_rf_wait, psd_grd_wait, coil, nargout=0)
    if FLAG_PLOT:
        input("Press Enter in this Python console to close the MATLAB plot and continue...")
        eng.eval("close(gcf);", nargout=0)

    if FLAG_DEPLOY:
        deploy_script_path = Path(f'{output_dir}/deploy_batch_openmolli.sh')
        prep_pge2.prep_pge2_batch(
            [{"seq_path": Path(seq_filename), "description": f"MOLLI {scheme}"}],
            site=SITE,
            output_script_path=deploy_script_path,
        )
        print(f'[deploy] Generated deploy script: {deploy_script_path}')
        print(f'[deploy] Run it manually to push to the {SITE} scanner: bash {deploy_script_path}')
