"""
Gradient mechanical / acoustic resonance check for Pulseq sequences.

Reads the scanner's forbidden gradient frequencies and checks the PyPulseq
gradient spectrum (calculate_gradient_spectrum) against them:
  GE:      lock-out tables from /srv/nfs/psd/etc, in coil_data/ge/<coil>/
  Siemens: gradient-system .asc files, in coil_data/siemens/
           (asGPAParameters[i].sGCParameters.aflAcousticResonanceFrequency /
           ...Bandwidth: centre and full width in Hz, all axes, no amplitude
           gate; the same keys PyPulseq's asc_to_acoustic_resonances and
           seqeyes read)

GE file formats (comments start with '#', last token is a checksum):

  epiesp<COIL>.dat      Mechanical-resonance EPI echo-spacing lock-outs, per axis.
                        Per axis:  N, then N lines 'ESP_min_us ESP_max_us G_thresh_Gcm'
                        Frequency = 1 / (2 * ESP)  (stated in the file headers).
                        G_thresh = 0  -> lock out at any amplitude;
                        G_thresh > 0  -> lock out only above that amplitude.
  greAcousticLimit.<COIL>.<MAGNET>.dat
                        Acoustic TR lock-outs for 2D/3D FIESTA (bSSFP).
                        N, then N lines 'TR_min_us TR_max_us dTR'. Frequency = 1 / TR.
  greAcousticLimitEsp[.<COIL>].dat
                        Acoustic ESP lock-outs for multi-echo GRE (SWAN).
                        N, then N lines 'ESP_min_us ESP_max_us'. Frequency = 1 / (2 * ESP).

The 1/TR and 1/(2*ESP) mappings for the two acoustic files are inferred:
for HRMW they both land on ~270-320 Hz, which suggests that is right.

Orientation: lock-outs are per PHYSICAL axis, but the prescription (double
oblique for cardiac) mixes logical axes. The root-sum-of-squares spectrum over
x/y/z is invariant to any rotation, so the default check ('any' orientation)
compares that RSS spectrum against every axis's bands. That makes it an upper
bound for any single physical axis. 'logical' compares x->X, y->Y, z->Z,
which is only exact for an unrotated axial prescription.

Amplitudes: the spectrum is converted to an equivalent sinusoid amplitude
[mT/m] by calibrating with a pure sinusoid through the same spectrogram. A
readout burst shorter than the analysis window is averaged over the window,
so short bursts read lower than their instantaneous amplitude.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence as Seq, Tuple

import numpy as np
from scipy.signal import spectrogram

AXES = ("x", "y", "z")
GCM_TO_MTM = 10.0  # 1 G/cm = 10 mT/m


# ------------------------------------------------------------------ #
# Data containers
# ------------------------------------------------------------------ #
@dataclass
class ResonanceBand:
    f_lo: float              # [Hz]
    f_hi: float              # [Hz]
    axis: Optional[str]      # 'x' | 'y' | 'z' | None (all axes)
    kind: str                # 'mechanical' | 'acoustic'
    amp_thresh_mTm: float = 0.0   # lock-out applies only above this (0 = always)
    source: str = ""
    raw: str = ""             # original ESP/TR range for the report

    @property
    def center(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def bandwidth(self) -> float:
        return self.f_hi - self.f_lo


@dataclass
class CoilLimits:
    coil: str
    vendor: str = "GE"
    bands: List[ResonanceBand] = field(default_factory=list)
    provisional: bool = False
    notes: List[str] = field(default_factory=list)

    def for_axis(self, axis: Optional[str]) -> List[ResonanceBand]:
        return [b for b in self.bands if b.axis is None or axis is None or b.axis == axis]

    def as_pypulseq_resonances(self) -> List[dict]:
        """For seq.calculate_gradient_spectrum(acoustic_resonances=...) plotting."""
        return [{"frequency": b.center, "bandwidth": b.bandwidth} for b in self.bands]


# ------------------------------------------------------------------ #
# Parsing
# ------------------------------------------------------------------ #
def _numeric_lines(path: Path) -> List[List[float]]:
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        toks = re.split(r"\s+", line)
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            continue
    return rows


def _esp_us_to_band(esp_a: float, esp_b: float) -> Tuple[float, float]:
    f = sorted([1e6 / (2.0 * esp_a), 1e6 / (2.0 * esp_b)])
    return f[0], f[1]


def parse_epiesp(path) -> List[ResonanceBand]:
    """Mechanical ESP lock-outs, per axis X, Y, Z."""
    path = Path(path)
    rows = _numeric_lines(path)
    bands, i = [], 0
    for axis in AXES:
        if i >= len(rows):
            raise ValueError(f"{path.name}: ran out of lines before axis {axis}")
        n = int(rows[i][0]); i += 1
        for _ in range(n):
            r = rows[i]; i += 1
            esp_lo, esp_hi = r[0], r[1]
            thr = r[2] if len(r) > 2 else 0.0
            f_lo, f_hi = _esp_us_to_band(esp_lo, esp_hi)
            bands.append(ResonanceBand(
                f_lo, f_hi, axis, "mechanical", thr * GCM_TO_MTM, path.name,
                f"ESP {esp_lo:.0f}-{esp_hi:.0f} us" + (f", >{thr:g} G/cm" if thr > 0 else "")))
    # Remaining row should be the checksum only
    return bands


def parse_gre_acoustic_tr(path) -> List[ResonanceBand]:
    """FIESTA TR lock-outs -> fundamental 1/TR (all axes)."""
    path = Path(path)
    rows = _numeric_lines(path)
    n = int(rows[0][0])
    bands = []
    for r in rows[1:1 + n]:
        f = sorted([1e6 / r[0], 1e6 / r[1]])
        bands.append(ResonanceBand(f[0], f[1], None, "acoustic", 0.0, path.name,
                                   f"TR {r[0]:.0f}-{r[1]:.0f} us"))
    return bands


def parse_gre_acoustic_esp(path) -> List[ResonanceBand]:
    """Multi-echo GRE ESP lock-outs -> 1/(2 ESP) (all axes)."""
    path = Path(path)
    rows = _numeric_lines(path)
    n = int(rows[0][0])
    bands = []
    for r in rows[1:1 + n]:
        f_lo, f_hi = _esp_us_to_band(r[0], r[1])
        bands.append(ResonanceBand(f_lo, f_hi, None, "acoustic", 0.0, path.name,
                                   f"ESP {r[0]:.0f}-{r[1]:.0f} us"))
    return bands


# ------------------------------------------------------------------ #
# Coil -> file mapping
# ------------------------------------------------------------------ #
# epi: mechanical tables; gre_tr / gre_esp: acoustic tables (globs allowed).
# XRMW has no table of its own in /srv/nfs/psd/etc. Until the EPI PSD's mapping is
# confirmed, use the union of the generic wide-bore table (epiespW.dat, shared
# with VRMw/W_MP) and the generic default (epiesp.dat). Conservative.
_COIL_FILES: Dict[str, dict] = {
    "hrmw":     dict(epi=["epiespHRMw.dat"], gre_tr=["greAcousticLimit.HRMW.*.dat"],
                     gre_esp=["greAcousticLimitEsp.dat"]),
    "hrmb":     dict(epi=["epiespHRMb.dat"], gre_tr=[], gre_esp=[]),
    "hrmb_uhp": dict(epi=["epiespHRMbUHP.dat"], gre_tr=[], gre_esp=[]),
    "hrmb_7t":  dict(epi=["epiespHRMb.dat"], gre_tr=["greAcousticLimit.HRMB.7T.dat"], gre_esp=[]),
    "irmw":     dict(epi=["epiespIRMw.dat"], gre_tr=[], gre_esp=[]),
    "jxg":      dict(epi=["epiespJXg.dat"], gre_tr=[], gre_esp=[]),
    "vrmw":     dict(epi=["epiespVRMw.dat"], gre_tr=[], gre_esp=[]),
    "magnus":   dict(epi=["epiespMAGNUS.dat"], gre_tr=["greAcousticLimit.MAGNUS.*.dat"],
                     gre_esp=["greAcousticLimitEsp.MAGNUS.dat"]),
    "zrmw":     dict(epi=["epiespZRMw.1.5T.dat"], gre_tr=["greAcousticLimit.ZRMW.1.5T.dat"],
                     gre_esp=["greAcousticLimitEsp.ZRMW.1.5T.dat"]),
    "xrmw":     dict(epi=["epiespW.dat", "epiesp.dat"], gre_tr=[], gre_esp=[], provisional=True),
}


def load_ge_coil_limits(coil: str, coil_data_dir="coil_data/ge",
                        include_acoustic: bool = True) -> CoilLimits:
    """
    Load the lock-out bands for a GE gradient coil.

    coil_data_dir/<coil>/ is searched first (tables copied from that scanner),
    then coil_data_dir/*/ (the tables are release files, so any copy works).
    Bands from several files (e.g. greAcousticLimit.HRMW.{G3,LCC,ARES}) are
    combined as a union.
    """
    key = coil.lower()
    if key not in _COIL_FILES:
        raise KeyError(f"Unknown GE coil '{coil}'. Known: {sorted(_COIL_FILES)}")
    spec = _COIL_FILES[key]
    base = Path(coil_data_dir)
    search = [base / key] + sorted(p for p in base.glob("*") if p.is_dir() and p.name != key)

    def find(pattern: str) -> List[Path]:
        for d in search:
            hits = sorted(d.glob(pattern))
            if hits:
                return hits
        return []

    lim = CoilLimits(coil=key, provisional=spec.get("provisional", False))
    for pat in spec["epi"]:
        files = find(pat)
        if not files:
            raise FileNotFoundError(f"{pat} not found under {base}")
        for f in files:
            lim.bands += parse_epiesp(f)
    if include_acoustic:
        for pat in spec["gre_tr"]:
            for f in find(pat):
                lim.bands += parse_gre_acoustic_tr(f)
        for pat in spec["gre_esp"]:
            for f in find(pat):
                lim.bands += parse_gre_acoustic_esp(f)
    # Drop identical bands (e.g. greAcousticLimit.HRMW.LCC == .ARES)
    uniq, seen = [], set()
    for b in lim.bands:
        k = (round(b.f_lo, 3), round(b.f_hi, 3), b.axis, b.kind, b.amp_thresh_mTm)
        if k not in seen:
            seen.add(k); uniq.append(b)
    lim.bands = uniq
    if lim.provisional:
        lim.notes.append(
            f"No coil-specific table for {coil.upper()}; using union of {spec['epi']}. "
            "Confirm which table the product EPI reads on that scanner.")
    return lim


def load_siemens_asc_limits(asc_file) -> CoilLimits:
    """
    Forbidden frequencies from a Siemens gradient-system .asc file.

    Reads every asGPAParameters[i].sGCParameters entry (several gradient modes
    can be listed), skips zero entries and takes the union. Siemens enforces
    these for EPI gradient trains ('EGT'), so they are treated like GE's
    always-locked mechanical bands (any axis, no amplitude gate).
    """
    from pypulseq.utils.siemens.readasc import readasc
    asc_file = Path(asc_file)
    asc, _ = readasc(str(asc_file))
    gpa = asc.get("asGPAParameters")
    if not gpa:
        raise ValueError(f"{asc_file.name}: no asGPAParameters (not a gradient-system .asc?)")

    coil_type, bands, seen = None, [], set()
    for p in (gpa.values() if isinstance(gpa, dict) else gpa):
        gc = p.get("sGCParameters") if isinstance(p, dict) else None
        if not gc:
            continue
        coil_type = coil_type or gc.get("tType")
        freqs = gc.get("aflAcousticResonanceFrequency", {}) or {}
        bws = gc.get("aflAcousticResonanceBandwidth", {}) or {}
        seqs = gc.get("atAcousticResonanceConcernedSeq", {}) or {}
        items = freqs.items() if isinstance(freqs, dict) else enumerate(freqs)
        for k, f in items:
            bw = bws.get(k, 0) if isinstance(bws, dict) else bws[k]
            if not f or not bw or (f, bw) in seen:
                continue
            seen.add((f, bw))
            tag = seqs.get(k, "") if isinstance(seqs, dict) else ""
            bands.append(ResonanceBand(
                f - bw / 2, f + bw / 2, None, "mechanical", 0.0, asc_file.name,
                f"{f:g} +/- {bw / 2:g} Hz" + (f" ({tag})" if tag else "")))
    if not bands:
        raise ValueError(f"{asc_file.name}: no acoustic resonances found")
    return CoilLimits(coil=coil_type or asc_file.stem, vendor="Siemens", bands=bands)


# ------------------------------------------------------------------ #
# Spectrum + check
# ------------------------------------------------------------------ #
@dataclass
class BandResult:
    band: ResonanceBand
    checked_against: str       # 'rss' or logical channel
    peak_freq: float           # [Hz] frequency of in-band peak
    equiv_amp_mTm: float       # equivalent sinusoid amplitude in band
    peak_grad_mTm: float       # peak |G| on that channel (for amplitude-gated bands)
    prominence: float          # equiv / median broadband level (150 Hz - max_frequency)
    status: str                # 'OK' | 'INFO' | 'GATED' | 'WARN' | 'FAIL'


@dataclass
class ResonanceReport:
    coil: str
    vendor: str
    results: List[BandResult]
    frequencies: np.ndarray
    spectra_mTm: Dict[str, np.ndarray]     # 'x','y','z','rss'
    orientation: str
    notes: List[str]
    unit: str = "G/cm"                      # display unit: 'G/cm' or 'mT/m'

    @property
    def _scale(self) -> float:
        return 1.0 / GCM_TO_MTM if self.unit == "G/cm" else 1.0

    @property
    def worst(self) -> str:
        order = {"OK": 0, "GATED": 0, "INFO": 0, "WARN": 1, "FAIL": 2}
        return max((r.status for r in self.results), key=lambda s: order[s], default="OK")

    @property
    def passed(self) -> bool:
        return self.worst != "FAIL"

    def summary(self) -> str:
        lines = [f"[resonance] {self.vendor} coil {self.coil.upper()}  |  orientation check: {self.orientation}  "
                 f"|  overall: {self.worst}"]
        for n in self.notes:
            lines.append(f"[resonance]   NOTE: {n}")
        lines.append(f"[resonance]   {'kind':<10} {'axis':<4} {'band [Hz]':>14} {'from':<26} "
                     f"{'peak@Hz':>8} {'equiv ' + self.unit:>10} {'x floor':>7} {'status':>6}")
        for r in sorted(self.results, key=lambda r: (r.band.kind, r.band.axis or "-", r.band.f_lo)):
            b = r.band
            lines.append(
                f"[resonance]   {b.kind:<10} {(b.axis or 'all').upper():<4} "
                f"{b.f_lo:6.0f}-{b.f_hi:<6.0f} {b.raw:<26.26} "
                f"{r.peak_freq:8.0f} {r.equiv_amp_mTm * self._scale:10.2f} {r.prominence:7.1f} {r.status:>6}")
        return "\n".join(lines)

    def plot(self, ax=None, title: Optional[str] = None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 4))
        f = self.frequencies
        for k, c in zip(("x", "y", "z"), ("C0", "C1", "C2")):
            ax.plot(f, self.spectra_mTm[k] * self._scale, c, lw=0.8, label=k)
        ax.plot(f, self.spectra_mTm["rss"] * self._scale, "k", lw=1.2, label="rss")
        colors = {"OK": "0.85", "GATED": "0.85", "INFO": "skyblue", "WARN": "orange", "FAIL": "red"}
        seen = set()
        for r in self.results:
            key = (r.band.f_lo, r.band.f_hi)
            if key in seen and r.status in ("OK", "GATED", "INFO"):
                continue
            seen.add(key)
            ax.axvspan(r.band.f_lo, r.band.f_hi, color=colors[r.status], alpha=0.35, lw=0,
                       hatch=None if r.band.kind == "mechanical" else "//")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel(f"Equivalent sinusoid amplitude [{self.unit}]")
        ax.set_title(title or f"Gradient spectrum vs {self.vendor} {self.coil.upper()} "
                              f"forbidden bands ({self.worst})")
        ax.legend(loc="upper right")
        ax.set_xlim(0, f[-1])
        return ax


def _sinusoid_calibration(dt: float, window_width: float, oversampling: float) -> float:
    """Peak spectrogram magnitude for a 1 [unit] sinusoid with calc_grad_spectrum's settings."""
    nwin = round(window_width / dt)
    nfft = round(oversampling * nwin)
    f0 = 700.0
    t = np.arange(4 * nwin) * dt
    _, _, sxx = spectrogram(np.sin(2 * np.pi * f0 * t), fs=1 / dt, mode="magnitude",
                            nperseg=nwin, noverlap=nwin // 2, nfft=nfft,
                            detrend="constant", window=("tukey", 1))
    return float(sxx.max(axis=0).mean())


def check_gradient_resonances(
    seq,
    limits: CoilLimits,
    orientation: str = "any",
    time_range: Optional[Seq[float]] = None,
    window_width: float = 0.05,
    frequency_oversampling: float = 3,
    max_frequency: float = 2000,
    warn_mTm: float = 2.0,
    fail_mTm: float = 5.0,
    acoustic: str = "info",
) -> ResonanceReport:
    """
    Check a pp.Sequence's gradient spectrum against coil lock-out bands.

    Status per band (equiv = in-band peak, as an equivalent sinusoid amplitude):
      Mechanical, threshold G_th > 0 (GE gates these on amplitude):
          GATED if peak |G| on the channel < G_th, else FAIL if equiv >= G_th,
          else WARN/OK by warn_mTm.
      Mechanical, G_th == 0 (always locked out by GE):
          FAIL if equiv >= fail_mTm, WARN if >= warn_mTm, else OK.
      Acoustic (noise, not hardware; GE's limits are bSSFP/SWAN TR/ESP bounds):
          flagged at >= warn_mTm as INFO (default; does not affect the overall
          status), or as WARN / FAIL (>= fail_mTm) with acoustic='warn' / 'fail'.
    warn_mTm / fail_mTm are judgement thresholds, not GE values. Spirals are
    broadband (~1-2 mT/m floor here), so the 'x floor' column (in-band peak /
    median level above 150 Hz) shows whether a band is a hot spot or just floor.
    Amplitude gating uses peak |G| over the whole time range (spoilers
    included), which is stricter than GE gating on the EPI readout amplitude.
    """
    if acoustic not in ("info", "warn", "fail"):
        raise ValueError("acoustic must be 'info', 'warn' or 'fail'")
    if orientation not in ("any", "logical"):
        raise ValueError("orientation must be 'any' or 'logical'")

    # Module-level function: the method is calculate_gradient_spectrum in the
    # mcencini fork and calc_grad_spectrum in some other releases.
    from pypulseq.Sequence.calc_grad_spectrum import calculate_gradient_spectrum
    spects, spect_rss, freqs, _ = calculate_gradient_spectrum(
        seq, max_frequency=max_frequency, window_width=window_width,
        frequency_oversampling=frequency_oversampling, time_range=time_range,
        plot=False, combine_mode="max")

    # Hz/m -> mT/m, then -> equivalent sinusoid amplitude
    gamma = seq.system.gamma
    cal = _sinusoid_calibration(seq.system.grad_raster_time, window_width, frequency_oversampling)
    to_mTm = 1e3 / gamma / cal
    spectra = {a: np.asarray(s) * to_mTm for a, s in zip(AXES, spects)}
    spectra["rss"] = np.asarray(spect_rss) * to_mTm

    # Peak instantaneous |G| per channel (for amplitude-gated bands)
    gw = seq.get_gradients(time_range=time_range)
    peak_g = {}
    for a, pp_ in zip(AXES, gw):
        if pp_ is None:
            peak_g[a] = 0.0
            continue
        t = np.arange(pp_.x[0], pp_.x[-1], seq.system.grad_raster_time)
        peak_g[a] = float(np.nanmax(np.abs(pp_(t)))) * 1e3 / gamma if t.size else 0.0
    peak_g["rss"] = float(np.sqrt(sum(v ** 2 for v in (peak_g[a] for a in AXES))))

    bb = freqs >= 150.0
    floor = {k: float(np.median(v[bb])) if np.any(bb) else np.nan for k, v in spectra.items()}

    results = []
    for b in limits.bands:
        if orientation == "any" or b.axis is None:
            chans = ["rss"] if orientation == "any" else list(AXES)
        else:
            chans = [b.axis]
        for ch in chans:
            m = (freqs >= b.f_lo) & (freqs <= b.f_hi)
            if not np.any(m):  # band narrower than the frequency grid
                m = np.zeros_like(freqs, dtype=bool)
                m[np.argmin(np.abs(freqs - b.center))] = True
            idx = np.flatnonzero(m)[np.argmax(spectra[ch][m])]
            eq = float(spectra[ch][idx])

            if b.kind == "acoustic":
                status = "OK"
                if acoustic == "fail" and eq >= fail_mTm:
                    status = "FAIL"
                elif eq >= warn_mTm:
                    status = {"info": "INFO", "warn": "WARN", "fail": "WARN"}[acoustic]
            elif b.amp_thresh_mTm > 0:
                if peak_g[ch] < b.amp_thresh_mTm:
                    status = "GATED"
                elif eq >= b.amp_thresh_mTm:
                    status = "FAIL"
                else:
                    status = "WARN" if eq >= warn_mTm else "OK"
            else:
                status = "FAIL" if eq >= fail_mTm else ("WARN" if eq >= warn_mTm else "OK")

            prom = eq / floor[ch] if floor[ch] > 0 else np.inf
            results.append(BandResult(b, ch, float(freqs[idx]), eq, peak_g[ch], prom, status))

    notes = list(limits.notes)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else np.nan
    res_hz = 2.0 / window_width  # Hann main-lobe half-width
    narrow = [b for b in limits.bands if b.bandwidth < res_hz]
    if narrow:
        notes.append(f"{len(narrow)} band(s) narrower than the ~{res_hz:.0f} Hz spectral resolution "
                     f"(window {window_width*1e3:.0f} ms, grid {df:.1f} Hz); leakage from nearby lines counts.")
    return ResonanceReport(limits.coil, limits.vendor, results, freqs, spectra, orientation, notes)


def check_and_report(seq, coil: Optional[str] = None, coil_data_dir="coil_data/ge",
                     asc_file=None, plot: bool = False, save_plot: Optional[str] = None,
                     unit: str = "G/cm", **kwargs) -> ResonanceReport:
    """
    Load limits, run the check, print the summary, optionally plot/save.
    GE: pass `coil` (e.g. 'hrmw'). Siemens: pass `asc_file` (gradient-system .asc).
    """
    if asc_file is not None:
        limits = load_siemens_asc_limits(asc_file)
    elif coil is not None:
        limits = load_ge_coil_limits(coil, coil_data_dir)
    else:
        raise ValueError("Pass coil= (GE) or asc_file= (Siemens).")
    if unit not in ("G/cm", "mT/m"):
        raise ValueError("unit must be 'G/cm' or 'mT/m'")
    rep = check_gradient_resonances(seq, limits, **kwargs)
    rep.unit = unit  # display only; thresholds (warn_mTm, fail_mTm) stay in mT/m
    print(rep.summary())
    if plot or save_plot:
        import matplotlib.pyplot as plt
        ax = rep.plot()
        if save_plot:
            ax.figure.savefig(save_plot, dpi=150, bbox_inches="tight")
        if plot:
            plt.show()
        else:
            plt.close(ax.figure)
    if rep.worst == "FAIL":
        warnings.warn(f"Gradient resonance check FAILED for {limits.vendor} coil "
                      f"{limits.coil.upper()}", stacklevel=2)
    return rep
