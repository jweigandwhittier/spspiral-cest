"""continuous_spiral.py as a pulserver server-mode plugin (pge3): pulsed spiral CEST.

Deployed as sequences/sequence<N>.py (N >= 50) and selected on the console as the PSD
pulserver<N>. It builds, for what the operator enters, the sequence continuous_spiral.py writes
for GE (FLAG_GE, rotext rotation) and make_pge3_protocol.py merges into one protocol:

    per offset:  pislquant receive-gain TRs (exc + unrotated readout, no saturation)
                 then N_TRs x [Gaussian sat pulse -> 3-axis CEST spoiler -> excitation
                 (-> slice refocus) -> golden-angle-rotated VDS spiral -> rewinder + slice spoiler]
    offsets but the first are preceded by `recovery` seconds of pure delay

with continuous_spiral.py's own code: utils/vds.py for the spiral and utils/spsp_exc.py for
the SPSP excitations, both deployed beside this plugin in sequences/src/, and standard
pypulseq (as there) for every event. Labels and definitions are those of the merged
file-mode protocol, so recon_spspiral_cest.py reconstructs both alike.

DIFFERENCES from continuous_spiral.py (GE, defaults) + make_pge3_protocol.py, and why:
  D1  Rasters and dead times come from the scanner's system, not system_ge. They are the
      values the interpreter plays with; continuous_spiral.py's (4/2/2/4 us rasters,
      rf_dead 100 us, rf_ringdown 60 us, adc_dead 20 us) are what pulserver states for GE,
      and definitions DesignRaster*/DesignDeadTimes record what was used.
  D2  Gradient design limits are DESIGN_MAX_GRAD 30 mT/m and DESIGN_MAX_SLEW 78 T/m/s exactly
      as in continuous_spiral.py. Only the 3-axis CEST spoiler (0.8 x 30 = 24 mT/m on x, y
      and z at once) is capped, at the limit the scanner hands the prescription: an oblique
      plane derates that limit (obloptimize) so that three axes fit, and the spoiler is then
      weaker than in the file. CestSpoilerAmp_mT_m records what was played. Any other
      event a plane would push past the hardware is refused by the physical-frame check,
      not redesigned (strict_limits), as the file-mode protocol would be.
  D3  The SPSP excitations cannot use EXC_MAX_SLEW = 130 T/m/s: GE axes here are 119.6.
      Binomial: TBW 3.0 at 110 T/m/s (TBW 3.5, the default, needs >= 130 at 8 mm); see
      BINOMIAL_TBW. SLR (7 sub-pulses): 115 T/m/s, same k = 0 design (7.93 vs 7.96 ms).
      EXC_MAX_GRAD stays 33 mT/m. The TE-matched reference (FLAG_ADJUST_TE) is matched to
      that binomial.
  D4  FLAG_SPSP (SPSP saturation), FLAG_SIM (BMCTool sequence) and FLAG_ZSPEC's GE sweep are
      not here: the sat pulse is the Gaussian; a Z-spectrum is offset table 3 (the same
      zspec_offsets_ppm) in one series, as make_pge3_protocol.py --preset zspec merges it.
  D5  No .pge2 conversion, psdRfWait/psdGrdWait/coil site parameters or deploy script:
      pulserver plays this design directly and applies its own GE timing.
  D6  TRID labels are kept as written (CALIB 1, PREP 2, EXC 3, RO 4); SET/LIN/DUMMYSCAN are
      added on each ADC block exactly as make_pge3_protocol.py adds them.
  D7  Excitation 3 (pypulseqpp make_spsp_pulse) has no counterpart in continuous_spiral.py.
  D8  pulserver's receive-gain prescan replaces pge2's pislquant use. Every readout but the
      first offset's pislquant TRs carries NOPRESCAN = 1, so the prescan acquires those 4
      (unsaturated, unrotated: the strongest signal of the scan) and stops after them,
      instead of playing the first offset's whole train. The pislquant TRs of every offset
      are kept for identical magnetization history and are DUMMYSCAN.
  D9  The console sets what continuous_spiral.py hard-codes: fov, nx, slice thickness, flip,
      interleaves, b1p, tp, seq_dur (time per offset), the offset table, the recovery and
      the excitation. Defaults are its values. ADC dwell (10 us) is fixed, so the console
      bandwidth field is not offered. One sat pulse per TR, as there.
  D10 Offset table 4 (single offset) has no counterpart in continuous_spiral.py: one train at
      the offset in user22 (ppm), no 75 ppm reference and no recovery delay. Set user22 to
      75 for an M0 series. The recon makes the offset image only (no Z/MTRasym/B0 maps).
  Verified (compare_ref.py): for excitations 0, 1, 2 and 4 every block of the design (4188
  blocks for the sinc, 3 offsets) equals continuous_spiral.py's GE .seq files, run with
  the D3 settings, to the .seq file's precision: durations exact, gradients within 3e-6
  of max grad, RF within 5e-7 of peak, RF/ADC phases within 5e-6 rad, rotations exact.

@author: jonah
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os

import numpy as np

import pypulseq as pps          # what continuous_spiral.py builds with: every event is made by it
import pypulseqpp as pp         # pulserver's: Sequence, rotation, labels and the make_spsp_pulse option

from pulserver.design import Description, FloatParam, IntParam, SequencePlugin, StatedParam, TimeParam
from pulserver.protocol import ImagingMode, UIParam

NAME = "spiral_cest"

# ---- continuous_spiral.py constants (GE path) ---------------------------------------------
DESIGN_MAX_GRAD = 30.0          # mT/m
DESIGN_MAX_SLEW = 78.0          # mT/m/ms = T/m/s
EXC_MAX_GRAD = 33.0             # mT/m, SPSP excitation design
SPIRAL_DESIGN_MARGIN_DIVISOR = math.sqrt(2)   # readout + rewinder slew margin for rotation
ADC_DWELL = 10e-6               # hard-coded there to keep BWPP (SNR)
MAX_ADC_SAMPLES = 8192
SPOIL_RISE_TIME = 1e-3          # CEST spoiler
SPOIL_DUR = 6.5e-3
SPOIL_AMP_FRACTION = 0.8        # of max grad
N_SPOIL_CYCLES = 4              # end-of-TR slice spoiler
RF_SPOILING_INC = 117.0         # deg
SAT_TIME_BW = 0.2
SAT_APODIZATION = 0.5
SAT_DELAY = 100e-6
PISLQUANT = 4
FAT_PPM = -3.4
GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))

# ---- make_pge3_protocol.py ------------------------------------------------------------------
MAX_DELAY_BLOCK_S = 1.0

_ZSPEC = np.round(np.concatenate((np.array([75.00]), np.arange(-10, -5, 1), np.arange(-5, 5.01, 0.2),
                                  np.arange(6, 10.01, 1))), 2)
OFFSET_TABLES = {               # acquisition order
    0: [75.0, 2.0, -2.0],                       # continuous_spiral.py offsets_ppm
    1: [75.0, 3.5, -3.5],
    2: [75.0, 2.0, -2.0, 3.5, -3.5],
    3: [float(o) for o in _ZSPEC],              # continuous_spiral.py zspec_offsets_ppm
    4: None,                                    # single offset: [single_offset_ppm] (D10)
}
SINGLE_OFFSET_TABLE = 4

# ---- excitations (console user27) -----------------------------------------------------------
# SPSP pulses play on logical z only: a single-axis waveform rotated into any plane puts at most
# its own slew on each physical axis, so they are designed at fixed limits (D3) and are the same
# pulse at every plane angle. A scanner below them is refused by the physical-frame check.
EXCITATIONS = {
    0: ("sinc", None),          # continuous_spiral.py default (FLAG_SPSP_EXC = FLAG_ADJUST_TE = False)
    1: ("binomial", 110.0),     # FLAG_SPSP_EXC, spsp_exc_mode 'binomial'
    2: ("slr", 115.0),          # FLAG_SPSP_EXC, spsp_exc_mode 'slr'
    3: ("pypulseqpp", 110.0),   # D7
    4: ("tematched", 110.0),    # FLAG_ADJUST_TE: sub-pulse matched to excitation 1
}
BINOMIAL_TBW = 3.0


def _load(name):
    """utils/<name>.py, deployed beside this plugin (sequences<N>.py links into src/)."""
    here = os.path.dirname(os.path.realpath(__file__))
    path = os.path.join(here, f"{name}.py")
    if not os.path.exists(path):
        raise ValueError(f"spiral_cest needs {name}.py from utils/ beside the plugin ({path})")
    spec = importlib.util.spec_from_file_location(f"spiral_cest_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _opts(system, max_grad_mT_m, max_slew_T_m_s):
    """Standard-pypulseq Opts on the scanner's rasters/dead times (D1) at the given limits."""
    return pps.Opts(max_grad=max_grad_mT_m, grad_unit="mT/m", max_slew=max_slew_T_m_s, slew_unit="T/m/s",
                    rf_ringdown_time=system.rf_ringdown_time, rf_dead_time=system.rf_dead_time,
                    adc_dead_time=system.adc_dead_time, grad_raster_time=system.grad_raster_time,
                    adc_raster_time=system.adc_raster_time, rf_raster_time=system.rf_raster_time,
                    block_duration_raster=system.block_duration_raster, B0=system.B0)


def _mT_m(system, value_hz_m):
    return value_hz_m / system.gamma * 1e3


def _T_m_s(system, value_hz_m_s):
    return value_hz_m_s / system.gamma


def _excitation(system, exc_mode, flip_angle_deg, slice_thickness):
    """continuous_spiral.py's excitation block: rf_exc, gz_exc, gzr, gzr_duration, info dict.

    `system` is the design system (D2). Also returns the sinc's slice-select area, the spoiler
    reference continuous_spiral.py keeps for every variant.
    """
    if exc_mode not in EXCITATIONS:
        raise ValueError(f"excitation {exc_mode} does not exist (0..{max(EXCITATIONS)})")
    name, slew = EXCITATIONS[exc_mode]
    flip = np.deg2rad(flip_angle_deg)
    rf_exc, gz_exc, gzr = pps.make_sinc_pulse(flip_angle=flip, duration=1e-3, slice_thickness=slice_thickness,
                                              apodization=0.5, time_bw_product=8.0, system=system,
                                              return_gz=True, delay=system.rf_dead_time, use="excitation")
    gz_exc_ref_area = gz_exc.area
    defs = {"ExcPulse": "sinc", "ExcTEMatched": 0}
    te_pre = te_post = 0.0
    if name == "sinc":
        return rf_exc, gz_exc, gzr, pps.calc_duration(gzr), gz_exc_ref_area, None, defs

    system_exc = copy.deepcopy(system)
    system_exc.max_grad = EXC_MAX_GRAD * 1e-3 * system.gamma
    system_exc.max_slew = slew * system.gamma
    defs |= {"ExcDesignMaxSlew_T_m_s": slew, "ExcDesignMaxGrad_mT_m": EXC_MAX_GRAD}

    if name == "pypulseqpp":
        pq_sys = pp.Opts(max_grad=EXC_MAX_GRAD, grad_unit="mT/m", max_slew=slew, slew_unit="T/m/s",
                         rf_ringdown_time=system.rf_ringdown_time, rf_dead_time=system.rf_dead_time,
                         grad_raster_time=system.grad_raster_time, rf_raster_time=system.rf_raster_time,
                         block_duration_raster=system.block_duration_raster, B0=system.B0)
        rf, gz, reph = pp.make_spsp_pulse(flip, slice_thickness, 400.0, spectral_time_bandwidth_product=2.0,
                                          n_subpulses=8, spatial_time_bandwidth_product=3.0, system=pq_sys)
        defs |= {"ExcPulse": "pypulseqpp_spsp", "ExcSpectralBandwidth_Hz": 400.0, "ExcNSub": 8, "ExcTBW": 3.0}
        reph_dur = pp.calc_duration(reph) if reph is not None else 0.0
        return rf, gz, reph, reph_dur, gz_exc_ref_area, None, defs

    spsp = _load("spsp_exc")
    mode = "slr" if name == "slr" else "binomial"
    kwargs = {"tbw": BINOMIAL_TBW} if mode == "binomial" else {}
    try:
        rf_spsp, gz_spsp, info = spsp.design_spsp_exc(system_exc, flip_angle=flip, slice_thickness=slice_thickness,
                                                      mode=mode, fat_ppm=FAT_PPM, slice_offset=0.0, **kwargs)
    except ValueError as err:
        raise ValueError(f"{mode} SPSP does not fit {slew:g} T/m/s at {slice_thickness * 1e3:.1f} mm: {err}") from err
    if info.k != 0:
        raise ValueError(f"{mode} SPSP only fits at k = {info.k} ({info.block_duration * 1e3:.1f} ms); refused")

    if name in ("binomial", "slr"):
        # FLAG_SPSP_EXC: the slice refocus is built into gz, so there is no separate gzr
        defs |= {"ExcPulse": "spsp_fatnull", "ExcMode": info.mode, "ExcRFCenter": float(info.rf_center),
                 "ExcSubPulsePeriod": float(info.T_s), "ExcNSub": int(info.n_sub), "ExcTBW": float(info.tbw),
                 "ExcFatNull_Hz": float(info.f_fat)}
        return rf_spsp, gz_spsp, None, 0.0, gz_exc_ref_area, info, defs

    # FLAG_ADJUST_TE without FLAG_SPSP_EXC: profile-matched sub-pulse, TE- and interval-matched
    rf_exc, gz_exc, gzr = spsp.design_matched_subpulse(system, flip_angle=flip, slice_thickness=slice_thickness,
                                                       spsp_info=info, slice_offset=0.0)
    gzr_duration = pps.calc_duration(gzr) if gzr is not None else 0.0
    rt = system.grad_raster_time
    sinc_center = rf_exc.delay + pps.calc_rf_center(rf_exc)[0]
    sinc_te = pps.calc_duration(rf_exc, gz_exc) - sinc_center + gzr_duration
    spsp_te = info.block_duration - info.rf_center
    te_pre = np.round((info.rf_center - sinc_center) / rt) * rt
    te_post = np.round((spsp_te - sinc_te) / rt) * rt
    if te_pre < 0 or te_post < 0:
        raise ValueError(f"TE match needs non-negative padding (pre {te_pre * 1e3:.3f} ms, "
                         f"post {te_post * 1e3:.3f} ms)")
    rf_exc.delay = np.round((rf_exc.delay + te_pre) / system.rf_raster_time) * system.rf_raster_time
    gz_exc.delay = np.round((gz_exc.delay + te_pre) / rt) * rt
    gzr_duration = np.round((gzr_duration + te_post) / rt) * rt
    defs |= {"ExcPulse": "slr_subpulse", "ExcMode": info.mode, "ExcTBW": float(info.tbw), "ExcTEMatched": 1,
             "ExcTEPreDelay": float(te_pre), "ExcTEPostDelay": float(te_post)}
    return rf_exc, gz_exc, gzr, gzr_duration, gz_exc_ref_area, info, defs


def spiral_cest(system: pp.Opts | None = None, *,
                fov: float = 300e-3,
                n: int = 128,
                slice_thickness: float = 8e-3,
                flip_angle_deg: float = 12.0,
                n_shots: int = 12,
                b1_uT: float = 1.20,
                tp: float = 36e-3,
                offset_table: int = 0,
                single_offset_ppm: float = 3.5,
                seconds_per_offset: float = 12.0,
                recovery: float = 12.0,
                excitation: int = 0,
                self_gating: int = 0,
                heart_rate_bpm: float = 70.0,
                display_peak: float = 1000.0) -> pp.Sequence:
    """continuous_spiral.py (GE) merged as make_pge3_protocol.py does; see the module docstring.

    Parameters (continuous_spiral.py names in brackets)
    ----------
    fov [fov], n [nx], slice_thickness [slice_thickness], flip_angle_deg [flip_angle],
    n_shots [n_interleaves], b1_uT [b1p], tp [tp], seconds_per_offset [seq_dur],
    offset_table : index into OFFSET_TABLES [offsets_ppm / zspec_offsets_ppm]; 4 = single offset
    single_offset_ppm : the offset of table 4 (D10); ignored by the other tables
    recovery : pure delay before every offset but the first [make_pge3_protocol --recovery]
    excitation : index into EXCITATIONS [FLAG_SPSP_EXC / FLAG_ADJUST_TE / spsp_exc_mode]
    self_gating, heart_rate_bpm : recon_spspiral_cest.py's CestSelfGating / CestHeartRateBpm
    display_peak : recon_spspiral_cest.py's CestDisplayPeak (stored value of the first offset
        image's 99th percentile); recon only, the sequence does not change with it
    """
    system = pp.Opts() if system is None else system
    if int(offset_table) not in OFFSET_TABLES:
        raise ValueError(f"offset table {offset_table} does not exist (0..{max(OFFSET_TABLES)})")
    if int(offset_table) == SINGLE_OFFSET_TABLE:
        offsets = [float(single_offset_ppm)]
    else:
        offsets = OFFSET_TABLES[int(offset_table)]

    # D2: continuous_spiral.py's design limits as they are. The limits the scanner hands are
    # what a design aims for, not what it is held to (that is the physical-frame check), and
    # they carry a margin (29.7 mT/m on a 33 mT/m axis), so they are not applied here.
    max_grad, max_slew = DESIGN_MAX_GRAD, DESIGN_MAX_SLEW
    dsys = _opts(system, max_grad, max_slew)
    gamma_hz = dsys.gamma * 1e-6
    freq = gamma_hz * dsys.B0
    align = lambda t: np.ceil(t / dsys.grad_raster_time) * dsys.grad_raster_time   # noqa: E731
    tp = align(tp)

    rf_exc, gz_exc, gzr, gzr_duration, gz_exc_ref_area, spsp_info, exc_defs = _excitation(
        dsys, int(excitation), flip_angle_deg, slice_thickness)
    gzr_pad = pps.make_delay(gzr_duration) if gzr is not None else None

    # Spiral
    vds = _load("vds")
    resolution = fov / n
    max_kspace_radius = 0.5 / resolution
    sampling_period = dsys.grad_raster_time
    fov_coefficients = [fov, -1 / 4 * fov]
    rsys = copy.deepcopy(dsys)
    rsys.max_slew = dsys.max_slew / SPIRAL_DESIGN_MARGIN_DIVISOR
    _, g, *_ = vds.variable_density_spiral_trajectory(system=rsys, sampling_period=sampling_period,
                                                      n_interleaves=int(n_shots), fov_coefficients=fov_coefficients,
                                                      max_kspace_radius=max_kspace_radius)
    num_grad_samples = np.shape(g)[0]
    active_grad_time = num_grad_samples * dsys.grad_raster_time
    sampling_time = active_grad_time - 2 * dsys.adc_dead_time
    max_samples = int(np.floor(sampling_time / ADC_DWELL))
    adc_total_samples = max_samples - (max_samples % 4)
    if adc_total_samples > MAX_ADC_SAMPLES:
        raise ValueError(f"{adc_total_samples} ADC samples per spiral arm ({sampling_time * 1e3:.1f} ms) "
                         f"exceed {MAX_ADC_SAMPLES}: {int(n_shots)} shots at matrix {int(n)}, "
                         f"FOV {fov * 1e3:.0f} mm; use more shots or a smaller matrix")
    adc = pps.make_adc(num_samples=adc_total_samples, dwell=ADC_DWELL, delay=dsys.adc_dead_time, system=dsys)
    gx_ro_ref = pps.make_arbitrary_grad(channel="x", waveform=np.real(g), first=0, delay=adc.delay, system=dsys)
    gy_ro_ref = pps.make_arbitrary_grad(channel="y", waveform=np.imag(g), first=0, delay=adc.delay, system=dsys)
    gx_rew_ref, *_ = pps.make_extended_trapezoid_area(area=-gx_ro_ref.area, channel="x", grad_start=gx_ro_ref.last,
                                                      grad_end=0, system=rsys)
    gy_rew_ref, *_ = pps.make_extended_trapezoid_area(area=-gy_ro_ref.area, channel="y", grad_start=gy_ro_ref.last,
                                                      grad_end=0, system=rsys)

    # Echo time: RF isocentre -> k-space centre (start of the centre-out spiral)
    braster = dsys.block_duration_raster
    round_block = lambda t: np.ceil(np.round(t / braster, 6)) * braster              # noqa: E731
    exc_block_duration = round_block(pps.calc_duration(rf_exc, gz_exc))
    if exc_defs["ExcPulse"] == "spsp_fatnull":
        exc_rf_center = spsp_info.rf_center
    else:
        exc_rf_center = rf_exc.delay + pps.calc_rf_center(rf_exc)[0]
    refocus_block_duration = round_block(gzr_duration) if gzr is not None else 0.0
    te = exc_block_duration - exc_rf_center + refocus_block_duration + gx_ro_ref.delay

    spoil_area = N_SPOIL_CYCLES / slice_thickness - gz_exc_ref_area / 2
    gz_spoil = pps.make_trapezoid(channel="z", area=spoil_area, system=rsys)

    # Saturation (FLAG_SPSP False): Gaussian, peak scaled to b1p
    sat_pulse = pps.make_gauss_pulse(flip_angle=np.pi, duration=tp, time_bw_product=SAT_TIME_BW,
                                     apodization=SAT_APODIZATION, delay=SAT_DELAY,
                                     freq_offset=offsets[0] * freq, system=dsys, use="preparation")
    sat_pulse.signal = sat_pulse.signal * (b1_uT * gamma_hz / np.max(np.abs(sat_pulse.signal)))
    # 0.8 x max grad on x, y and z at once: rotated, a physical axis can carry up to sqrt(3) of it.
    # It is the one event capped at the handed limit, which an oblique plane derates (obloptimize).
    spoil_amp = min(SPOIL_AMP_FRACTION * dsys.max_grad, system.max_grad)
    gx_sp, gy_sp, gz_sp = [pps.make_trapezoid(channel=c, system=dsys, amplitude=spoil_amp, duration=SPOIL_DUR,
                                              rise_time=SPOIL_RISE_TIME) for c in "xyz"]

    # Number of TRs
    prep_duration = pps.calc_duration(sat_pulse) + pps.calc_duration(gx_sp, gy_sp, gz_sp)
    exc_duration = pps.calc_duration(rf_exc, gz_exc) + gzr_duration
    readout_duration = pps.calc_duration(gx_ro_ref, gy_ro_ref)
    max_rewinder_duration = max(pps.calc_duration(gx_rew_ref), pps.calc_duration(gy_rew_ref),
                                pps.calc_duration(gz_spoil))
    tr = align(prep_duration + exc_duration + readout_duration + max_rewinder_duration)
    n_trs = int(np.floor(seconds_per_offset / tr))
    if n_trs < 1:
        raise ValueError(f"{seconds_per_offset:.2f} s per offset holds no {tr * 1e3:.1f} ms TR")
    angles = np.mod(np.arange(n_trs) * GOLDEN_ANGLE, 2 * np.pi)
    rotations = [pp.make_rotation(float(a)) for a in angles]

    calib_label = pp.make_label("TRID", "SET", 1)
    prep_label = pp.make_label("TRID", "SET", 2)
    exc_label = pp.make_label("TRID", "SET", 3)
    ro_label = pp.make_label("TRID", "SET", 4)

    def set_labels(s, line, dummy):                 # make_pge3_protocol.py, on every ADC block
        # NOPRESCAN (D8): only the first offset's pislquant readouts set the receive gain
        return [pp.make_label("SET", "SET", s), pp.make_label("LIN", "SET", line),
                pp.make_label("DUMMYSCAN", "SET", int(dummy)),
                pp.make_label("NOPRESCAN", "SET", int(not (dummy and s == 0)))]

    seq = pp.Sequence(system)
    for s, offset_ppm in enumerate(offsets):
        if s > 0 and recovery > 0:                   # make_pge3_protocol.add_recovery
            k = max(1, math.ceil(recovery / MAX_DELAY_BLOCK_S - 1e-9))
            each = round(recovery / k / braster) * braster
            for _ in range(k):
                seq.add_block(pps.make_delay(each))
        sat_pulse.freq_offset = offset_ppm * freq
        rf_phase = 0.0
        rf_inc = 0.0
        for _ in range(PISLQUANT):                  # receive-gain TRs (D8)
            rf_exc.phase_offset = rf_phase / 180 * np.pi
            adc.phase_offset = rf_phase / 180 * np.pi
            seq.add_block(rf_exc, gz_exc, calib_label)
            if gzr is not None:
                seq.add_block(gzr, gzr_pad)
            seq.add_block(gx_ro_ref, gy_ro_ref, adc, *set_labels(s, 0, True))
            seq.add_block(gx_rew_ref, gy_rew_ref, gz_spoil)
            rf_inc = divmod(rf_inc + RF_SPOILING_INC, 360.0)[1]
            rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]
        for line in range(n_trs):
            rf_exc.phase_offset = rf_phase / 180 * np.pi
            adc.phase_offset = rf_phase / 180 * np.pi
            seq.add_block(sat_pulse, prep_label)
            seq.add_block(gx_sp, gy_sp, gz_sp)
            seq.add_block(rf_exc, gz_exc, exc_label)
            if gzr is not None:
                seq.add_block(gzr, gzr_pad)
            rot = rotations[line]
            seq.add_block(rot, gx_ro_ref, gy_ro_ref, adc, ro_label, *set_labels(s, line, False))
            seq.add_block(rot, gx_rew_ref, gy_rew_ref, gz_spoil)
            rf_inc = divmod(rf_inc + RF_SPOILING_INC, 360.0)[1]
            rf_phase = divmod(rf_phase + rf_inc, 360.0)[1]

    definitions = {
        # continuous_spiral.py
        "FOV": [fov, fov, slice_thickness], "N_TRs": n_trs, "TR": float(tr), "TE": float(te), "Nx": int(n),
        "FlipAngle": float(flip_angle_deg), "MaxAdcSegmentLength": int(adc_total_samples),
        "pislquant": PISLQUANT, "RotationAngles_rad": [float(a) for a in angles],
        **exc_defs,
        # make_pge3_protocol.py
        "Name": NAME, "Matrix": [int(n), int(n), 1], "Offsets_ppm": [float(o) for o in offsets],
        "N_Offsets": len(offsets), "N_TRs_per_offset": n_trs, "RecoveryDelay_s": float(recovery),
        # this plugin
        "SatB1Peak_uT": float(b1_uT), "SatPulseDuration_s": float(tp), "SatShape": "gauss",
        "DesignMaxGrad_mT_m": float(max_grad), "DesignMaxSlew_T_m_s": float(max_slew),
        "CestSpoilerAmp_mT_m": float(_mT_m(dsys, spoil_amp)),
        "DesignRasters_us": [dsys.grad_raster_time * 1e6, dsys.rf_raster_time * 1e6,
                             dsys.adc_raster_time * 1e6, dsys.block_duration_raster * 1e6],
        "DesignDeadTimes_us": [dsys.rf_dead_time * 1e6, dsys.rf_ringdown_time * 1e6, dsys.adc_dead_time * 1e6],
        "CestSelfGating": int(self_gating), "CestHeartRateBpm": float(heart_rate_bpm),
        "CestDisplayPeak": float(display_peak),
        "ReconParameters": "Offsets_ppm N_TRs_per_offset TR CestSelfGating CestHeartRateBpm "
                           "CestDisplayPeak",
    }
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    return seq


class SpiralCest(SequencePlugin):
    app = spiral_cest
    strict_limits = True        # refuse rather than re-design at a lower slew
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.TWO_D),
        UIParam.FLIP: FloatParam("flip_angle_deg", unit="deg", range_min=1.0, range_max=40.0),
        UIParam.FOV: FloatParam("fov", unit="mm", scale=1e-3, range_min=100.0, range_max=450.0),
        UIParam.NX: IntParam("n", range_min=64, range_max=256, range_incr=2),
        UIParam.NUM_SHOTS: IntParam("n_shots", range_min=1, range_max=64),
        UIParam.SLICE_THICKNESS: FloatParam("slice_thickness", unit="mm", scale=1e-3, range_min=3.0, range_max=20.0),
        UIParam.user_name(20): Description("Sat peak B1 (uT)"),
        UIParam.user_value(20): FloatParam("b1_uT", unit="uT", range_min=0.1, range_max=6.0, range_incr=0.05),
        UIParam.user_name(21): Description("Sat pulse duration"),
        UIParam.user_value(21): TimeParam("tp", range_min=2000, range_max=200_000),
        UIParam.user_name(22): Description("Single offset (ppm), offset table 4"),
        UIParam.user_value(22): FloatParam("single_offset_ppm", unit="ppm", range_min=-100.0,
                                           range_max=100.0, range_incr=0.05),
        UIParam.user_name(23): Description("Recon display peak (image brightness)"),
        UIParam.user_value(23): FloatParam("display_peak", range_min=100.0, range_max=30000.0,
                                           range_incr=100.0),
        UIParam.user_name(24): Description("Offsets: 0 2 1 3.5 2 both 3 Z 4 single"),
        UIParam.user_value(24): IntParam("offset_table", range_min=0, range_max=max(OFFSET_TABLES)),
        UIParam.user_name(25): Description("Time per offset"),
        UIParam.user_value(25): TimeParam("seconds_per_offset", range_min=1_000_000, range_max=60_000_000),
        UIParam.user_name(26): Description("Recovery between offsets"),
        UIParam.user_value(26): TimeParam("recovery", range_min=0, range_max=20_000_000),
        UIParam.user_name(27): Description("Exc: 0 sinc 1 binom 2 SLR 3 pp 4 TEmatch"),
        UIParam.user_value(27): IntParam("excitation", range_min=0, range_max=max(EXCITATIONS)),
        UIParam.user_name(28): Description("Recon self-gating: 0 off 1 on"),
        UIParam.user_value(28): IntParam("self_gating", range_min=0, range_max=1),
        UIParam.user_name(29): Description("Approximate heart rate (bpm)"),
        UIParam.user_value(29): FloatParam("heart_rate_bpm", unit="bpm", range_min=30.0, range_max=180.0,
                                           range_incr=1.0),
    }
