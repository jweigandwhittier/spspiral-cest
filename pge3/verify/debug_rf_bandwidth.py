"""Find which RF pulse of spiral_cest's design breaks pypulseq's calc_rf_bandwidth, and why.

pulserver's conversion calls pypulseqpp.calc_rf_bandwidth on every distinct RF pulse; that
hands the pulse to pypulseq's routine, whose flank search fails ("index 0 is out of bounds")
when the spectrum it computes has no sample above the cutoff -- in practice when it is all
NaN or all zero. This prints, per pulse, what pypulseq receives and what it computes.

Usage, from the repository root, after test_plugin.py has made pge3/test_out/<name>/plugins:
    python pge3/verify/debug_rf_bandwidth.py [--exc 1]
"""

import argparse
import importlib
import importlib.util
import math
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pypulseq as pps
import pypulseqpp as pq

HERE = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--exc", type=int, default=1)
ap.add_argument("--plugins", default=str(HERE / "test_out" / "spiral_cest_test" / "plugins"))
a = ap.parse_args()

print(platform.platform(), "| python", platform.python_version(), "| numpy", np.__version__,
      "| pypulseq", version("pypulseq"), "| pypulseqpp", version("pypulseqpp"), "| pulserver", version("pulserver"))

M = importlib.import_module("pypulseqpp._calc_rf_bandwidth")
upstream, seen_inputs = M._upstream, []
M._upstream = lambda measured, *rest: (seen_inputs.append((measured, rest)), upstream(measured, *rest))[1]

spec = importlib.util.spec_from_file_location("spiral_cest", Path(a.plugins) / "spiral_cest.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
system = pq.Opts(max_grad=33, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", rf_ringdown_time=60e-6,
                 rf_dead_time=100e-6, adc_dead_time=20e-6, grad_raster_time=4e-6, adc_raster_time=2e-6,
                 rf_raster_time=2e-6, block_duration_raster=4e-6, B0=3.0)
seq = sc.spiral_cest(system, excitation=a.exc, seconds_per_offset=1.0, recovery=0.5)

seen = set()
n_blocks = seq.num_blocks() if callable(seq.num_blocks) else seq.num_blocks
for i in range(1, min(n_blocks, 60) + 1):
    b = seq.get_block(i)
    if b.rf is None:
        continue
    key = (len(b.rf.signal), round(float(np.max(np.abs(b.rf.signal))), 3))
    if key in seen:
        continue
    seen.add(key)
    print(f"\nblock {i}: {len(b.rf.signal)} samples, peak {key[1]} Hz, freq_offset {b.rf.freq_offset:.1f} Hz, "
          f"phase {b.rf.phase_offset:.3f}, signal finite {bool(np.all(np.isfinite(b.rf.signal)))}")
    seen_inputs.clear()
    try:
        r = pq.calc_rf_bandwidth(b.rf, dt=system.rf_raster_time, compat=False)
        print("   calc_rf_bandwidth OK:", getattr(r, "bandwidth", r))
    except Exception as e:                                                  # noqa: BLE001
        print("   calc_rf_bandwidth FAILS:", type(e).__name__, e)
    if not seen_inputs:
        continue
    m, (cutoff, _, _, dw, dt) = seen_inputs[0]
    t, sig = np.asarray(m.t, float), np.asarray(m.signal)
    print(f"   pypulseq gets: n={len(t)} t=[{t[0]:.6e}, {t[-1]:.6e}] min dt={np.diff(t).min():.3e} "
          f"freq_offset={m.freq_offset} freq_ppm={getattr(m, 'freq_ppm', None)} phase={m.phase_offset} "
          f"signal finite={bool(np.all(np.isfinite(sig)))} |signal| max={np.abs(sig).max():.4g} dw={dw} dt={dt}")
    # pypulseq's own steps, one by one
    tc, _ = pps.calc_rf_center(m)
    nn = round(1 / dw / dt)
    tt = np.arange(-math.floor(nn / 2), math.ceil(nn / 2) - 1) * dt
    rf_signal = sig * np.exp(1j * m.phase_offset + 2 * math.pi * m.freq_offset * t)
    rfs = np.interp(xp=t - tc, fp=rf_signal, x=tt)
    spec_ = np.fft.fftshift(np.fft.fft(np.fft.fftshift(rfs)))
    print(f"   steps: centre {tc:.6e} s | modulated signal finite {bool(np.all(np.isfinite(rf_signal)))} | "
          f"resampled nonzero {int(np.count_nonzero(rfs))} of {len(rfs)}, finite {bool(np.all(np.isfinite(rfs)))} | "
          f"spectrum max {np.nanmax(np.abs(spec_)) if np.any(np.isfinite(spec_)) else 'nan'}, "
          f"NaN {int(np.isnan(spec_).sum())}")

# ---- the same measurement inside pulserver's own generate call --------------------------------
print("\n--- inside pulserver's generate (the call that fails) ---")
import io
import sys
import traceback

import pulserver.host._service as svc
import pulserver.ir._source as src
from pulserver._cli import main as cli

measured_rows = src._spectrum_row


def spy(event, raster):
    t, sig = np.asarray(event.t, float), np.asarray(event.signal)
    print(f"   _spectrum_row: n={len(t)} t=[{t[0]:.6e}, {t[-1]:.6e}] raster={raster} "
          f"delay={getattr(event, 'delay', None)} |signal| max={np.abs(sig).max() if len(sig) else 'empty'} "
          f"finite={bool(np.all(np.isfinite(sig)))} freq={event.freq_offset} phase={event.phase_offset}")
    try:
        return measured_rows(event, raster)
    except Exception:
        np.savez(HERE / "test_out" / "failing_rf.npz", t=t, signal=sig, raster=raster)
        print("   ^ this one fails; its waveform is saved in pge3/test_out/failing_rf.npz")
        raise


src._spectrum_row = spy
calls = {"list": svc.list_protocol, "validate": svc.validate, "generate": svc.generate, "import": svc.import_chain}
svc.call = lambda name, **inputs: (0, calls[name](**inputs))
limits = HERE / "limits_mr750w.txt"
sys.argv = ["pulserver", "design", "generate", "--plugins", a.plugins, "--plugin", "spiral_cest",
            "--limits", str(limits), "--store", str(HERE / "test_out" / "debug_store"), "--scan", "debug"]
sys.stdin = io.StringIO(f"[Protocol]\nuser27_value: {a.exc}\nuser25_value: 1000000\nuser26_value: 500000\n[Protocol End]\n")
try:
    cli()
    print("   generate succeeded")
except SystemExit:
    pass
except Exception:                                                           # noqa: BLE001
    traceback.print_exc(limit=-4)
