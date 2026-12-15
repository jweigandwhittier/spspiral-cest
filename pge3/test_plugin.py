#!/usr/bin/env python3
"""Test spiral_cest.py the way the scanner runs it, and show what pulserver will play.

Run from the repository root (pulserver, pypulseqpp, pypulseq, sigpy and seqeyes installed):

    python pge3/test_plugin.py                              # defaults, opens SeqEyes
    python pge3/test_plugin.py --exc 1 --time-per-offset 4 --recovery 2
    python pge3/test_plugin.py --set user24_value=3 --scan   # Z-spectrum, virtual scan + recon
    python pge3/test_plugin.py --rotation 0.8 0.36 -0.48 -0.6 0.48 -0.64 0 0.8 0.6 --center 20 -35 40

Steps, each printed as it runs; files go to --out (default pge3/test_out/<name>/):
  1  plugin    spiral_cest.py + utils/vds.py + utils/spsp_exc.py copied into <out>/plugins/,
               as they sit side by side in sequences/src/ on the scanner
  2  list      the console listing (pulserver design list)
  3  generate  design, check and store as predownload does (pulserver design generate);
               a refusal stops here with the design server's reason
  4  export    the stored design as a Pulseq 1.5.1 text file, design.seq (what SeqEyes opens),
               with its key definitions
  5  validate  pulserver validate: the segmented cache plays what the file says
  6  pulserver the representation the PSD plays (sequence.pseg): subsequences, segments,
               RF table, readouts, scan time -> ir_summary.json; the playout of the scan and
               of the receive-gain prescan -> played_scan.png, played_prescan.png
               (first --plot-blocks blocks: RF magnitude and gx/gy/gz as played)
  7  scan      (--scan) pulserver's virtual scanner with --rotation/--center, then
               recon_spspiral_cest.py on its raw data -> DICOM series in <out>/dicom/
  8  seqeyes   design.seq in SeqEyes (--no-seqeyes to skip)

The virtual scanner does not hand oblique planes derated (obloptimize) limits, as the
scanner does; give --limits a derated file to test that.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def step(n, title):
    print(f"\n=== {n}  {title} " + "=" * max(0, 70 - len(title)))


# pulserver's command line, run by this interpreter, so it is always this environment's pulserver
PULSERVER = [sys.executable, "-c",
             "import sys; from pulserver._cli import main; sys.argv[0] = 'pulserver'; sys.exit(main())"]


def run(cmd, stdin=None, check=True):
    print("$", " ".join(str(c) for c in cmd))
    if cmd and cmd[0] == "pulserver":
        cmd = PULSERVER + list(cmd[1:])
    p = subprocess.run([str(c) for c in cmd], input=stdin, text=True, capture_output=True)
    if p.stdout.strip():
        print(p.stdout.rstrip())
    if p.stderr.strip():
        print(p.stderr.rstrip(), file=sys.stderr)
    if check and p.returncode:
        sys.exit(f"step failed (exit {p.returncode})")
    return p


def protocol_block(values):
    return "[Protocol]\n" + "".join(f"{k}: {v}\n" for k, v in values.items()) + "[Protocol End]\n"


def plot_playout(seq_path, png, n_blocks, prescan, gamma=42.576e6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pulserver import ir

    p = ir.playout(seq_path, waveforms=True, prescan=ir.Prescan() if prescan else None)
    b, pos = p["blocks"], p["positions"]
    n = min(n_blocks, len(b["duration_us"]))
    fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
    t0 = 0.0
    gt, gw, gspan = b["gradient_time_us"], b["gradient_waveform_hz_per_m"], b["gradient_span"]
    row = {(int(sg), int(ps)): r for r, (sg, ps) in enumerate(zip(pos["segment"], pos["position"]))}
    for i in range(n):
        for k, name in enumerate("xyz"):
            s, e = (int(v) for v in gspan[i, k])
            if e > s:
                ax[1 + k].plot((t0 + gt[s:e]) * 1e-3, gw[s:e] / gamma * 1e3, lw=0.8, color=f"C{k}")
        pi = row.get((int(b["segment"][i]), int(b["position"][i])), -1)
        if b["rf_use"][i] and pi >= 0:
            s, e = (int(v) for v in np.asarray(pos["rf_span"][pi]).ravel()[:2])
            if e > s:
                rt, rw = np.asarray(pos["rf_time_us"][s:e]), np.asarray(pos["rf_waveform_hz"][s:e])
                ax[0].plot((t0 + rt) * 1e-3, np.abs(rw) * float(b["rf_amp_hz"][i]) / gamma * 1e6, lw=0.8, color="k")
        if b["adc"][i]:
            d = float(b["adc_delay_us"][i]); w = float(b["adc_samples"][i]) * float(b["adc_dwell_ns"][i]) * 1e-3
            for a in ax:
                a.axvspan((t0 + d) * 1e-3, (t0 + d + w) * 1e-3, color="C3", alpha=0.08, lw=0)
        t0 += float(b["duration_us"][i])
    for a, lab in zip(ax, ["|RF| [uT]", "gx [mT/m]", "gy [mT/m]", "gz [mT/m]"]):
        a.set_ylabel(lab); a.grid(alpha=0.3)
    ax[-1].set_xlabel("time [ms] (block durations as played; shaded: ADC)")
    what = "receive-gain prescan" if prescan else "scan"
    fig.suptitle(f"pulserver playout of the {what}: first {n} of {len(b['duration_us'])} blocks "
                 f"(mode {p['mode']}, {p['instances']} segment instances, {p['loads']} wave loads)")
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)
    return p


DEBUG_VALUES = {}


def debug_app(plugins, a):
    """Run spiral_cest.spiral_cest in this process with the --limits system, to show where it fails."""
    import importlib.util
    import traceback
    import pypulseqpp as pq
    lim = {}
    for line in Path(a.limits).read_text().splitlines():
        if ":" in line and not line.startswith("["):
            k, v = (x.strip() for x in line.split(":", 1))
            try:
                lim[k] = float(v)
            except ValueError:
                lim[k] = v
    system = pq.Opts(**lim)
    spec = importlib.util.spec_from_file_location("spiral_cest", plugins / "spiral_cest.py")
    sc = importlib.util.module_from_spec(spec)
    kwargs = {}
    if a.exc is not None: kwargs["excitation"] = a.exc
    if a.offset_table is not None: kwargs["offset_table"] = a.offset_table
    if a.single_offset is not None: kwargs["single_offset_ppm"] = a.single_offset
    if a.time_per_offset is not None: kwargs["seconds_per_offset"] = a.time_per_offset
    if a.recovery is not None: kwargs["recovery"] = a.recovery
    print(f"   spiral_cest(system, **{kwargs})   (--set entries are not passed here)")
    try:
        spec.loader.exec_module(sc)
        seq = sc.spiral_cest(system, **kwargs)
        print("   the app itself succeeds: the refusal comes from what pulserver does with the design.")
    except Exception:                                                       # noqa: BLE001
        traceback.print_exc()
        return
    print("   Running the generate call in this process, with pulserver's error handler bypassed:")
    try:
        import io
        import pulserver.host._service as svc
        from pulserver._cli import main as cli
        calls = {"list": svc.list_protocol, "validate": svc.validate, "generate": svc.generate,
                 "import": svc.import_chain}
        svc.call = lambda name, **inputs: (0, calls[name](**inputs))
        argv, stdin = sys.argv, sys.stdin
        sys.argv = ["pulserver", "design", "generate", "--plugins", str(plugins), "--plugin", "spiral_cest",
                    "--limits", str(a.limits), "--store", str(plugins.parent / "debug_store"), "--scan", "debug"]
        sys.stdin = io.StringIO(protocol_block(DEBUG_VALUES))
        try:
            cli()
        finally:
            sys.argv, sys.stdin = argv, stdin
    except SystemExit:
        pass
    except Exception:                                                       # noqa: BLE001
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exc", type=int, help="user27: 0 sinc 1 binomial 2 SLR 3 pypulseqpp 4 TE-matched")
    ap.add_argument("--offset-table", type=int, help="user24: 0 +/-2 ppm, 1 +/-3.5, 2 both, 3 Z-spectrum, 4 single (--single-offset)")
    ap.add_argument("--single-offset", type=float, help="user22: the offset [ppm] of offset table 4")
    ap.add_argument("--time-per-offset", type=float, help="user25 [s]")
    ap.add_argument("--recovery", type=float, help="user26 [s]")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="any console entry, e.g. nx=96")
    ap.add_argument("--limits", default=str(HERE / "limits_mr750w.txt"))
    ap.add_argument("--name", default="spiral_cest_test")
    ap.add_argument("--out", help="output directory (default pge3/test_out/<name>)")
    ap.add_argument("--plot-blocks", type=int, default=30)
    ap.add_argument("--scan", action="store_true", help="also run the virtual scanner and the recon")
    ap.add_argument("--rotation", nargs=9, type=float, help="with --scan: logical-to-physical rotation, row major")
    ap.add_argument("--center", nargs=3, type=float, help="with --scan: FOV centre [mm]")
    ap.add_argument("--no-seqeyes", action="store_true")
    a = ap.parse_args()

    values = {}
    if a.exc is not None: values["user27_value"] = a.exc
    if a.offset_table is not None: values["user24_value"] = a.offset_table
    if a.single_offset is not None: values["user22_value"] = a.single_offset
    if a.time_per_offset is not None: values["user25_value"] = int(round(a.time_per_offset * 1e6))
    if a.recovery is not None: values["user26_value"] = int(round(a.recovery * 1e6))
    for kv in a.set:
        k, v = kv.split("=", 1); values[k] = v
    block = protocol_block(values)
    DEBUG_VALUES.update(values)
    out = Path(a.out) if a.out else HERE / "test_out" / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    from importlib.metadata import PackageNotFoundError, version
    vers = {}
    for pkg in ("pulserver", "pypulseqpp", "pypulseq", "sigpy", "bartorch"):
        try:
            vers[pkg] = version(pkg)
        except PackageNotFoundError:
            vers[pkg] = "not installed"
    print("versions:", ", ".join(f"{k} {v}" for k, v in vers.items()))
    if vers["pulserver"] == "not installed":
        sys.exit("pulserver is not installed in this environment (see the README's test section)")

    step(1, "plugin, as deployed in sequences/src/")
    plugins = out / "plugins"; plugins.mkdir()
    for src in (HERE / "spiral_cest.py", REPO / "utils" / "vds.py", REPO / "utils" / "spsp_exc.py"):
        if not src.exists():
            sys.exit(f"missing {src}")
        shutil.copy2(src, plugins / src.name); print("  ", src)
    common = ["--plugins", plugins, "--plugin", "spiral_cest"]

    step(2, "console listing")
    run(["pulserver", "design", "list", *common])

    step(3, "generate (predownload's design and checks)")
    print(block.rstrip())
    store = out / "store"
    p = run(["pulserver", "design", "generate", *common, "--limits", a.limits, "--store", store, "--scan", a.name],
            stdin=block, check=False)
    if p.returncode:
        print("\nrefused: the reason is above (what the console would show at download).")
        print("Calling the plugin's app directly, for the full traceback:")
        debug_app(plugins, a)
        sys.exit(1)
    design_dir = next((store / a.name).iterdir())
    seq_bin = design_dir / "sequence.seq"
    manifest = json.loads((design_dir / "manifest.json").read_text())
    m = manifest.get
    print(f"   design {m('id', design_dir.name)}: limits aimed at {m('design_max_grad_mt_per_m', '?')} mT/m, "
          f"{m('design_max_slew_t_per_m_per_s', '?')} T/m/s; strict {m('strict_limits', '?')}, "
          f"slew passes {m('slew_passes', '?')}; versions {m('versions', '?')}")

    step(4, "export Pulseq 1.5.1 text for SeqEyes")
    import pypulseqpp as pq
    seq = pq.io.read(str(seq_bin))
    seq_txt = out / "design.seq"
    seq.write(str(seq_txt))
    nb = seq.num_blocks() if callable(seq.num_blocks) else seq.num_blocks
    print(f"   {seq_txt}  ({nb} blocks, {seq.duration()[0]:.3f} s)")
    for k in ("ExcPulse", "ExcMode", "ExcTBW", "TE", "TR", "N_TRs_per_offset", "Offsets_ppm", "RecoveryDelay_s",
              "MaxAdcSegmentLength", "DesignMaxGrad_mT_m", "DesignMaxSlew_T_m_s", "CestSpoilerAmp_mT_m"):
        try:
            v = seq.get_definition(k)
        except Exception:                                                   # noqa: BLE001
            v = None
        if v is not None and len(v) and v != [""]:
            v = v if len(v) > 1 else v[0]
            if isinstance(v, list) and len(v) > 8:
                v = f"{v[:8]} ... ({len(v)})"
            print(f"   {k:22s} {v}")

    step(5, "pulserver validate (cache against file)")
    run(["pulserver", "validate", seq_bin], check=False)

    step(6, "pulserver representation (sequence.pseg)")
    from pulserver import ir
    summ = ir.summary(seq_bin, None, cache_ext=".pseg")
    (out / "ir_summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: np.asarray(o).tolist()))
    print(f"   {summ['num_subsequences']} subsequence(s), {summ['num_segments']} segments, "
          f"{summ['total_readouts']} readouts of <= {summ['max_adc_samples']} samples, "
          f"{summ['total_duration_us'] * 1e-6:.3f} s")
    for i, sub in enumerate(summ["subsequences"]):
        print(f"   subsequence {i}: repetition {sub['tr_duration_us'] * 1e-3:.2f} ms x {sub['num_trs']}, "
              f"{sub['tr_size']} blocks each; SPL {sub['spl_peak_db']} dB (-1: not checked)")
        for j, rf in enumerate(sub["rf"]):
            print(f"     rf {j}: {rf['flip_angle_deg']:8.2f} deg  bandwidth {rf['bandwidth_hz']:9.1f} Hz  "
                  f"{rf['num_bands']} band(s)")
    for j, seg in enumerate(summ.get("segments", [])):
        brief = {k: seg[k] for k in seg if not isinstance(seg[k], (list, dict))}
        print(f"   segment {j}: {brief}")
    for pre in (False, True):
        png = out / ("played_prescan.png" if pre else "played_scan.png")
        pl = plot_playout(seq_bin, png, a.plot_blocks, pre)
        print(f"   {'prescan' if pre else 'scan   '}: {len(pl['blocks']['duration_us'])} blocks played, "
              f"{pl['instances']} segment instances, "
              f"{float(np.sum(pl['blocks']['duration_us'])) * 1e-6:.3f} s -> {png.name}")

    if a.scan:
        step(7, "virtual scan + recon_spspiral_cest.py")
        cmd = ["pulserver", "scan", *common, "--limits", a.limits, "--store", out / "scan_store",
               "--mrd", out / "raw.h5", "--protocol", out / "protocol.txt"]
        (out / "protocol.txt").write_text(block)
        if a.rotation: cmd += ["--rotation", *a.rotation]
        if a.center: cmd += ["--center", *a.center]
        run(cmd)
        run(["pulserver", "replay", out / "raw.h5", "--plugin", HERE / "recon_spspiral_cest.py",
             "--store", out / "scan_store", "--output", out / "dicom", "--dicom"])
        series = {}
        for f in sorted((out / "dicom").glob("*.dcm")):
            key = f.name.rsplit("_", 1)[0]; series[key] = series.get(key, 0) + 1
        for k, v in series.items():
            print(f"   {v:4d}  {k}")

    if not a.no_seqeyes:
        step(8, "SeqEyes")
        try:
            import seqeyes
            seqeyes.seqeyes(str(seq_txt))
        except Exception as e:                                              # noqa: BLE001
            print(f"   SeqEyes did not open ({e}); open {seq_txt} yourself")
    print(f"\nall files in {out}")


if __name__ == "__main__":
    main()
