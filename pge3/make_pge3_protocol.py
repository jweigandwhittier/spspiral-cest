#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build pge3 (pulserver interpreter) protocols from the existing GE spiral-CEST .seq files.

pge2 needed one .pge per saturation offset, so a Z-spectrum or an MTRasym set was many
series. pulserver plays a .seq directly, so this script merges the per-offset GE .seq files
written by continuous_spiral.py into ONE labelled .seq: one series, one raw file, and one
online reconstruction that sees every offset.

Nothing in the source files is changed. Every block is copied as written (same RF, gradients,
rotations, TRID segments); only these are added:

  labels on every ADC block (pulserver maps them onto MRD counters/flags for the recon)
    SET        index of the saturation offset (acquisition order)
    LIN        TR index within the offset
    DUMMYSCAN  1 on the pislquant receive-gain TRs at the head of each offset file, 0 after.
               pulserver runs its own gain calibration, so these are just dummy TRs now;
               the recon drops them.
  a recovery delay before every offset but the first (default 5 x T1 = 12 s, as the
    combined Siemens ZSPEC sequence uses), split into <= 1 s pure-delay blocks
  definitions
    Matrix           [Nx, Nx, 1]   (pulserver sizes the image header from it)
    Offsets_ppm      offset of each SET, acquisition order
    ReconParameters  names of the definitions pulserver copies into the MRD header,
                     where recon_spspiral_cest.py reads them

Usage (any environment with pypulseqpp; `pip install pulserver` brings it):

    python pge3/make_pge3_protocol.py --preset mtrasym_spspexc
    python pge3/make_pge3_protocol.py --preset zspec --recovery 6
    python pge3/make_pge3_protocol.py --name my_set --offsets 75 3.5 -3.5 \
        --pattern "sequences/ge/continuous_spiral_gauss_{off}_ppm_spspexc_ge.seq"

Outputs go to pge3/sequences/<name>.seq. Run from the repository root.

@author: jonah
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pypulseqpp as pp

REPO = Path(__file__).resolve().parents[1]
GE_DIR = REPO / "sequences" / "ge"
OUT_DIR = REPO / "pge3" / "sequences"

# Z-spectrum sweep exactly as continuous_spiral.py / recon_zspec_example.py define it
_ZSPEC_SWEEP = np.round(np.concatenate((np.arange(-10, -5, 1),
                                        np.arange(-5, 5.01, 0.2),
                                        np.arange(6, 10.01, 1))), 2)

# name -> (offsets in acquisition order, filename pattern relative to the repo)
PRESETS = {
    # MTRasym at +/-2 ppm with the M0 reference first, plain sinc excitation
    "mtrasym": ([75.0, 2.0, -2.0],
                "sequences/ge/continuous_spiral_gauss_{off}_ppm_ge.seq"),
    # Same with the SPSP lipid-nulling excitation
    "mtrasym_spspexc": ([75.0, 2.0, -2.0],
                        "sequences/ge/continuous_spiral_gauss_{off}_ppm_spspexc_ge.seq"),
    # Same with the TE-matched binomial sub-pulse reference excitation
    "mtrasym_binom_tematch": ([75.0, 2.0, -2.0],
                              "sequences/ge/continuous_spiral_gauss_{off}_ppm_binom_tematch_ge.seq"),
    # Full Z-spectrum: M0 then the -10..+10 ppm sweep (62 offsets)
    "zspec": ([75.0, *_ZSPEC_SWEEP.tolist()],
              "sequences/ge/continuous_spiral_zspec_gauss_{off}_ppm_ge.seq"),
}

LABELS_ADDED = ("SET", "LIN", "DUMMYSCAN")
MAX_DELAY_BLOCK_S = 1.0


def offset_tag(offset_ppm):
    """75.0 -> '75p0', -2.0 -> '-2p0', 0.2 -> '0p2' (continuous_spiral.py's file naming)."""
    return str(float(offset_ppm)).replace(".", "p")


def read_rasters(path):
    """Raster times from a .seq [DEFINITIONS] block (pypulseqpp needs them on the new Sequence)."""
    keys = {"GradientRasterTime": 4e-6, "RadiofrequencyRasterTime": 2e-6,
            "AdcRasterTime": 2e-6, "BlockDurationRaster": 4e-6}
    found = {}
    with open(path) as f:
        in_defs = False
        for line in f:
            s = line.strip()
            if s == "[DEFINITIONS]":
                in_defs = True
                continue
            if in_defs:
                if s.startswith("["):
                    break
                parts = s.split()
                if parts and parts[0] in keys and len(parts) > 1:
                    found[parts[0]] = float(parts[1])
    return {**keys, **found}


def definition(seq, name, default=None):
    value = seq.get_definition(name)
    if value is None or (isinstance(value, (list, tuple, np.ndarray)) and len(value) == 0):
        return default
    return value


def scalar(value):
    return value[0] if isinstance(value, (list, tuple, np.ndarray)) else value


def add_recovery(seq, seconds, raster):
    """Pure-delay blocks totalling `seconds`, none longer than MAX_DELAY_BLOCK_S."""
    n = max(1, math.ceil(seconds / MAX_DELAY_BLOCK_S - 1e-9))
    each = math.ceil(seconds / n / raster - 1e-9) * raster
    for _ in range(n):
        seq.add_block(pp.make_delay(each))


def build(name, offsets, files, recovery_s, b0_tesla=3.0, recon=None):
    rasters = read_rasters(files[0])
    system = pp.Opts(grad_raster_time=rasters["GradientRasterTime"],
                     rf_raster_time=rasters["RadiofrequencyRasterTime"],
                     adc_raster_time=rasters["AdcRasterTime"],
                     block_duration_raster=rasters["BlockDurationRaster"],
                     B0=b0_tesla)
    out = pp.Sequence(system)

    ref = None                       # definitions every file must share (same trajectory/geometry)
    n_trs_per_offset = None
    for s, (offset, path) in enumerate(zip(offsets, files)):
        src = pp.io.read(str(path))
        defs = dict(fov=tuple(np.round(np.asarray(definition(src, "FOV"), float), 6)),
                    nx=int(scalar(definition(src, "Nx"))),
                    n_adc=int(scalar(definition(src, "MaxAdcSegmentLength"))),
                    n_trs=int(scalar(definition(src, "N_TRs"))),
                    pislquant=int(scalar(definition(src, "pislquant", 0))),
                    angles=tuple(np.round(np.asarray(definition(src, "RotationAngles_rad"), float), 6)))
        written = float(scalar(definition(src, "Offset_ppm", np.nan)))
        if np.isfinite(written) and not np.isclose(written, offset, atol=1e-6):
            raise ValueError(f"{path.name} says Offset_ppm {written}, expected {offset}")
        if ref is None:
            ref = defs
            n_trs_per_offset = defs["n_trs"]
            first = src
        elif {k: v for k, v in defs.items()} != ref:
            diff = [k for k in defs if defs[k] != ref[k]]
            raise ValueError(f"{path.name} differs from {files[0].name} in {diff}: "
                             "offsets of one protocol must share their readout and train")
        for label in LABELS_ADDED:
            if len(src.label_blocks(label)):
                raise ValueError(f"{path.name} already sets {label}; refusing to overwrite it")

        if s > 0 and recovery_s > 0:
            add_recovery(out, recovery_s, rasters["BlockDurationRaster"])

        n_adc_blocks = 0
        for i in range(1, src.num_blocks + 1 if not callable(src.num_blocks) else src.num_blocks() + 1):
            b = src.get_block(i)
            if b.adc is not None:
                dummy = n_adc_blocks < defs["pislquant"]
                line = 0 if dummy else n_adc_blocks - defs["pislquant"]
                b.label = list(b.label or []) + [
                    pp.make_label("SET", "SET", s),
                    pp.make_label("LIN", "SET", line),
                    pp.make_label("DUMMYSCAN", "SET", int(dummy)),
                ]
                n_adc_blocks += 1
            out.add_block(b)
        expected = defs["pislquant"] + defs["n_trs"]
        if n_adc_blocks != expected:
            raise ValueError(f"{path.name}: {n_adc_blocks} ADC blocks, expected pislquant + N_TRs = {expected}")
        print(f"  SET {s:2d}: {offset:+7.2f} ppm  {path.name}  ({defs['pislquant']} dummy + {defs['n_trs']} TRs)")

    # Definitions: keep the source's (excitation design, TE, TR, angles, ...), then add ours
    for key in ("FOV", "Nx", "MaxAdcSegmentLength", "N_TRs", "TR", "TE", "FlipAngle", "ExcPulse",
                "ExcMode", "ExcTBW", "ExcTEMatched", "ExcRFCenter", "ExcSubPulsePeriod", "ExcNSub",
                "ExcFatNull_Hz", "ExcTEPreDelay", "ExcTEPostDelay", "pislquant", "RotationAngles_rad"):
        value = definition(first, key)
        if value is not None:
            out.set_definition(key, value)
    nx = ref["nx"]
    out.set_definition("Name", name)
    out.set_definition("Matrix", [nx, nx, 1])
    out.set_definition("Offsets_ppm", [float(o) for o in offsets])
    out.set_definition("N_Offsets", len(offsets))
    out.set_definition("N_TRs_per_offset", n_trs_per_offset)
    out.set_definition("RecoveryDelay_s", float(recovery_s))
    out.set_definition("SourceFiles", " ".join(p.name for p in files))
    listed = ["Offsets_ppm", "N_TRs_per_offset", "TR"]          # TR: the recon's self-gating rate
    for key, value in (recon or {}).items():
        out.set_definition(key, value)
        listed.append(key)
    out.set_definition("ReconParameters", " ".join(listed))

    ok, errors = out.check_timing()
    if not ok:
        for e in errors[:20]:
            print("  timing:", e)
        raise RuntimeError("timing check failed")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_fn = OUT_DIR / f"{name}.seq"
    out.write(str(out_fn))
    n_readouts = len(offsets) * (ref["pislquant"] + n_trs_per_offset)
    duration = float(out.duration()[0])
    print(f"Wrote {out_fn.relative_to(REPO)}: {len(offsets)} offsets, {n_readouts} readouts, "
          f"{duration / 60:.1f} min")
    if n_readouts > 254 * 4096:
        print("  NOTE: more readouts than one raw-data pass holds; pulserver splits it into passes "
              "(pass_mode 1, the default).")
    return out_fn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--name", help="output name (default: the preset's)")
    ap.add_argument("--offsets", type=float, nargs="+", help="offsets [ppm], acquisition order")
    ap.add_argument("--pattern", help="source file pattern relative to the repo, with {off} for the offset tag")
    ap.add_argument("--recovery", type=float, default=12.0,
                    help="recovery delay before each offset but the first [s] (default 12 = 5 x T1 of 2.4 s)")
    ap.add_argument("--b0", type=float, default=3.0, help="field strength [T] (labels only; offsets are in the files)")
    ap.add_argument("--recon", nargs="+", default=[], metavar="KEY=VALUE",
                    help="recon parameters for recon_spspiral_cest.py, e.g. CestMTRasymPpm='2 3.5' "
                         "CestNormRef=m0 CestBurnInTRs=20 (see the plugin's docstring)")
    args = ap.parse_args(argv)

    if args.preset:
        offsets, pattern = PRESETS[args.preset]
        name = args.name or f"spspiral_{args.preset}"
    else:
        if not (args.offsets and args.pattern and args.name):
            ap.error("give --preset, or --name, --offsets and --pattern")
        offsets, pattern, name = args.offsets, args.pattern, args.name
    if args.offsets:
        offsets = args.offsets
    if args.pattern:
        pattern = args.pattern

    files = [REPO / pattern.format(off=offset_tag(o)) for o in offsets]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit("Missing source .seq files (write them with continuous_spiral.py, FLAG_GE=True):\n  "
                 + "\n  ".join(str(m.relative_to(REPO)) for m in missing))
    recon = {}
    for item in args.recon:
        key, sep, value = item.partition("=")
        if not sep or not key or any(c.isspace() for c in key):
            ap.error(f"--recon takes KEY=VALUE, not {item!r}")
        numbers = value.split()
        try:
            recon[key] = [float(v) for v in numbers] if len(numbers) > 1 else float(value)
        except ValueError:
            recon[key] = value
    print(f"Building {name} from {len(files)} files")
    build(name, offsets, files, args.recovery, args.b0, recon)


if __name__ == "__main__":
    main()
