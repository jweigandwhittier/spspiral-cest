#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Session identity (scanner + day) and frequencies, read from the data, never entered by hand.

* twix_identity(dat_fn): scanner serial, session date, model and proton frequency from the header
  of the image scan in a Siemens .dat (VD/VE/XA multi-RAID or VB).
* dicom_identity(ds): the same from a DICOM (classic or XA Enhanced MR).
* resolve_f0(...): proton frequency: raw-data header first, DICOM second, vendor default last
  (Siemens 2.89 T, GE 3.0 T; the most fragile). The nominal MagneticFieldStrength tag is never used.
* programmed_f0_from_seq(seq_fn, offsets_ppm): the frequency the .seq used to turn the nominal ppm
  offsets into Hz, recovered from the saturation pulses' frequency offsets.
"""

import re
import struct
import numpy as np

GAMMA_HZ_T = 42.577478e6                     # 1H gyromagnetic ratio / 2pi [Hz/T]
VENDOR_B0_T = {'siemens': 2.89, 'ge': 3.0}   # last-resort defaults

# Siemens frame of reference UIDs: 1.3.12.2.1107.5.2.<model>.<serial>.<n>.<YYYYMMDDhhmmss...>
_FOR_RE = re.compile(r'1\.3\.12\.2\.1107\.5\.2\.\d+\.(\d+)\.\d+\.(\d{8})\d{6}')


# --------------------------------------------------------------------------- twix
def twix_header_texts(dat_fn, max_hdr=64 * 1024 * 1024):
    """Header text of every measurement in a Siemens .dat; the last one is the image scan."""
    texts = []
    with open(dat_fn, 'rb') as fh:
        hd0, n_meas = struct.unpack('<II', fh.read(8))
        if hd0 == 0 and 0 < n_meas <= 64:                    # VD+: MrParcRaidFileHeader
            offs = []
            for i in range(n_meas):
                fh.seek(8 + 152 * i)
                offs.append(struct.unpack('<IIQQ', fh.read(24))[2])
            for off in offs:
                fh.seek(off)
                n = struct.unpack('<I', fh.read(4))[0]
                if 0 < n <= max_hdr:
                    fh.seek(off)
                    texts.append(fh.read(n).decode('latin-1', errors='ignore'))
        elif 0 < hd0 <= max_hdr:                             # VB: header at the start
            fh.seek(0)
            texts.append(fh.read(hd0).decode('latin-1', errors='ignore'))
    return texts


def _xprot_string(txt, name):
    m = re.search(r'<ParamString\."' + re.escape(name) + r'">\s*\{\s*"([^"]*)"', txt)
    return m.group(1) if m else None


def twix_identity(dat_fn):
    """dict(serial, date 'YYYYMMDD', model, f0_hz, source) from the image scan's header (None where missing)."""
    out = dict(serial=None, date=None, model=None, f0_hz=None, source='twix')
    try:
        texts = twix_header_texts(dat_fn)
    except (OSError, struct.error):
        return out
    if not texts:
        return out
    txt = texts[-1]
    out['serial'] = _xprot_string(txt, 'DeviceSerialNumber')
    out['model'] = _xprot_string(txt, 'ManufacturersModelName')
    m = _FOR_RE.search(txt)                                  # FrameOfReference / tReferenceImage0
    if m:
        out['serial'] = out['serial'] or m.group(1)
        out['date'] = m.group(2)
    for pat in (r'sTXSPEC\.asNucleusInfo\[0\]\.lFrequency\s*=\s*(\d+)', r'<ParamLong\."lFrequency">\s*\{\s*(\d+)'):
        m = re.search(pat, txt)
        if m and float(m.group(1)) > 1e6:
            out['f0_hz'] = float(m.group(1))
            break
    return out


# --------------------------------------------------------------------------- DICOM
def _seq_get(ds, seq_kw, kw):
    for grp_kw in ('PerFrameFunctionalGroupsSequence', 'SharedFunctionalGroupsSequence'):
        if grp_kw in ds and len(ds[grp_kw].value):
            grp = ds[grp_kw].value[0]
            if seq_kw in grp and len(grp[seq_kw].value) and kw in grp[seq_kw].value[0]:
                return grp[seq_kw].value[0].data_element(kw).value
    return None


def dicom_identity(ds):
    """dict(serial, date 'YYYYMMDD', model, f0_hz, source) from a DICOM dataset."""
    serial = str(ds.get('DeviceSerialNumber', '') or '') or None
    date = None
    for k in ('AcquisitionDate', 'SeriesDate', 'StudyDate', 'ContentDate'):
        v = ds.get(k)
        if v:
            date = str(v)[:8]
            break
    if date is None and ds.get('AcquisitionDateTime'):
        date = str(ds.AcquisitionDateTime)[:8]
    m = _FOR_RE.search(str(ds.get('FrameOfReferenceUID', '')))
    if m:
        serial = serial or m.group(1)
        date = date or m.group(2)
    mhz = _seq_get(ds, 'MRImagingModifierSequence', 'TransmitterFrequency')
    if mhz is None and 'ImagingFrequency' in ds:
        mhz = ds.ImagingFrequency
    return dict(serial=serial, date=date, model=str(ds.get('ManufacturerModelName', '')) or None,
                f0_hz=None if mhz is None else float(mhz) * 1e6, source='DICOM')


# --------------------------------------------------------------------------- frequencies
def resolve_f0(twix_f0=None, second_f0=None, vendor='siemens', verbose=True, second_label='DICOM TransmitterFrequency'):
    """(f0 [Hz], source). Raw data first, a second source (DICOM or another raw file) next, vendor default last."""
    found = [(f, s) for f, s in ((twix_f0, 'twix lFrequency'), (second_f0, second_label)) if f]
    if found:
        f0, src = found[0]
    else:
        f0, src = VENDOR_B0_T[vendor] * GAMMA_HZ_T, f'vendor default ({VENDOR_B0_T[vendor]} T)'
    if verbose:
        for f, s in found:
            print(f'  f0 = {f / 1e6:.6f} MHz ({f / GAMMA_HZ_T:.4f} T) from {s}')
        if not found:
            print(f'  WARNING: no frequency in the raw data or DICOM; using the {src}.')
        if len(found) > 1 and abs(found[0][0] - found[1][0]) / f0 > 1e-4:
            print(f'  WARNING: the two frequencies differ by {abs(found[0][0] - found[1][0]):.0f} Hz.')
    return f0, src


def _read_seq_rf(seq_fn):
    """[RF] rows of a .seq as (freq_hz, freq_ppm, use) tuples; handles Pulseq 1.4 and 1.5 layouts."""
    rows, sec, version = [], None, None
    with open(seq_fn) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith('['):
                sec = s
                continue
            if sec == '[VERSION]' and s.startswith('minor'):
                version = int(s.split()[1])
            if sec != '[RF]' or not s or s.startswith('#'):
                continue
            p = s.split()
            if p[-1].isalpha():                       # 1.5: ... freqPPM phasePPM freq phase use
                rows.append((float(p[-3]), float(p[-5]), p[-1]))
            elif len(p) >= 8:                         # 1.4: id amp mag phase time delay freq phase
                rows.append((float(p[-2]), 0.0, None))
    return rows, version


def programmed_f0_from_seq(seq_fn, offsets_ppm, tol_ppm=0.02):
    """
    Frequency [Hz] the sequence used to turn nominal ppm offsets into Hz offsets, from the saturation
    pulses' frequency offsets in the .seq. Returns (f0_prog, note). f0_prog None means the offsets
    are already in scanner ppm (freqPPM used) or could not be recovered.
    """
    try:
        rows, _ = _read_seq_rf(seq_fn)
    except OSError as err:
        return None, f'could not read {seq_fn}: {err}'
    prep = [r for r in rows if r[2] in (None, 'p')]
    offs = np.asarray([o for o in offsets_ppm if o != 0], float)
    hz = np.array([r[0] for r in prep if r[0] != 0])
    ppm_col = np.array([r[1] for r in prep if r[1] != 0])
    if len(hz) == 0 and len(ppm_col):
        return None, 'offsets set in ppm in the .seq (freqPPM): already relative to the scanner frequency'
    if len(hz) == 0 or len(offs) == 0:
        return None, 'no frequency-offset saturation pulses found in the .seq'
    best = (0, None)
    ref = hz[np.argmax(np.abs(hz))]
    for o in np.unique(offs):                        # candidate Hz-per-ppm from the largest offset
        c = ref / o
        if c <= 0:
            continue
        n_match = sum(np.any(np.abs(h / c - offs) < tol_ppm) for h in hz)
        if n_match > best[0]:
            best = (n_match, c)
    n_match, c = best
    if c is None or n_match < max(3, 0.8 * len(hz)):
        return None, f'saturation frequencies do not map onto the nominal offsets ({n_match}/{len(hz)} matched)'
    return c * 1e6, f'{n_match}/{len(hz)} saturation pulses matched at {c:.3f} Hz/ppm'
