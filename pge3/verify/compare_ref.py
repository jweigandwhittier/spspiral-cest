"""Block-by-block comparison of spiral_cest.py's design with run_ref.py's GE .seq files.

Usage, from pge3/ (spiral_cest.py, vds.py, spsp_exc.py side by side):
    python verify/compare_ref.py <scratch repo> <excitation 0-4> <name>,<name>,<name>
with the three per-offset .seq names (75, 2, -2 ppm) under <scratch repo>/sequences/ge/.
"""
import sys, importlib.util, numpy as np, pypulseq as pps, pypulseqpp as pq
spec = importlib.util.spec_from_file_location('sc', 'spiral_cest.py'); sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
REF = sys.argv[1]; EXC = int(sys.argv[2]); names = sys.argv[3].split(',')
s = pq.Opts(max_grad=33, grad_unit='mT/m', max_slew=119.6, slew_unit='T/m/s', rf_ringdown_time=60e-6, rf_dead_time=100e-6,
            adc_dead_time=20e-6, grad_raster_time=4e-6, adc_raster_time=2e-6, rf_raster_time=2e-6, block_duration_raster=4e-6, B0=3.0)
seq = sc.spiral_cest(s, excitation=EXC)
refs = []
for n in names:
    r = pps.Sequence(); r.read(f'{REF}/sequences/ge/{n}.seq'); refs.append(r)
rot_ref = np.load(f'{REF}/rot.npy')
dt = 1e-6
def gsample(g, T):
    t = (np.arange(int(round(T/dt))) + 0.5) * dt
    if g is None: return np.zeros_like(t)
    if getattr(g, 'type', '') == 'trap' or hasattr(g, 'flat_time') and not hasattr(g, 'tt'):
        r_, f_, fa = g.rise_time, g.flat_time, g.fall_time
        tt = np.array([0, r_, r_+f_, r_+f_+fa]) + g.delay; w = np.array([0, 1, 1, 0]) * g.amplitude
    else:
        tt = np.asarray(g.tt) + g.delay; w = np.asarray(g.waveform)
    return np.interp(t, tt, w, left=0, right=0)
def rsample(rf, T):
    t = (np.arange(int(round(T/dt))) + 0.5) * dt
    if rf is None: return np.zeros(len(t), complex)
    x = np.asarray(rf.signal, complex); tt = np.asarray(rf.t) + rf.delay
    return np.interp(t, tt, x.real, left=0, right=0) + 1j*np.interp(t, tt, x.imag, left=0, right=0)
def labels(b):
    L = b.label
    if L is None: return {}
    L = L if isinstance(L, (list, tuple)) else (list(L.values()) if isinstance(L, dict) else [L])
    return {getattr(l, 'label', None): int(getattr(l, 'value', 0)) for l in L}
def angle(b):
    q = getattr(b, 'rotation', None)
    if q is None: return None
    q = np.asarray(q.quaternion); return float(np.mod(2*np.arctan2(q[3], q[0]), 2*np.pi))
nb = lambda x: x.num_blocks() if callable(getattr(x, 'num_blocks', None)) else len(x.block_events)
worst = dict(dur=0, g=0, rf=0, adcph=0, rfph=0, rffreq=0, rot=0); issues = []; ri = 0; pi = 0
P = nb(seq); recov = 0; ref_flat = [(k, i) for k, r in enumerate(refs) for i in range(1, nb(r)+1)]
gmax = s.max_grad
while pi < P:
    pi += 1; b = seq.get_block(pi)
    if b.rf is None and b.gx is None and b.gy is None and b.gz is None and b.adc is None and abs(b.block_duration - 1.0) < 1e-6:
        recov += 1; continue
    k, i = ref_flat[ri]; a = refs[k].get_block(i); rot_r = rot_ref[ri]; ri += 1
    T = max(b.block_duration, a.block_duration)
    worst['dur'] = max(worst['dur'], abs(b.block_duration - a.block_duration))
    for ch in 'xyz':
        d = np.abs(gsample(getattr(b, 'g'+ch), T) - gsample(getattr(a, 'g'+ch), T)).max() / gmax
        worst['g'] = max(worst['g'], d)
    ra, rb = rsample(a.rf, T), rsample(b.rf, T)
    if (a.rf is None) != (b.rf is None): issues.append((pi, 'rf presence'))
    if a.rf is not None:
        worst['rf'] = max(worst['rf'], np.abs(np.abs(ra) - np.abs(rb)).max() / max(np.abs(ra).max(), 1e-9))
        worst['rfph'] = max(worst['rfph'], abs(np.angle(np.exp(1j*(a.rf.phase_offset - b.rf.phase_offset)))))
        worst['rffreq'] = max(worst['rffreq'], abs(a.rf.freq_offset - b.rf.freq_offset))
    if (a.adc is None) != (b.adc is None): issues.append((pi, 'adc presence'))
    if a.adc is not None:
        for f in ('num_samples', 'dwell', 'delay'):
            if not np.isclose(getattr(a.adc, f), getattr(b.adc, f)): issues.append((pi, 'adc '+f))
        worst['adcph'] = max(worst['adcph'], abs(np.angle(np.exp(1j*(a.adc.phase_offset - b.adc.phase_offset)))))
    la, lb = labels(a), labels(b)
    if la.get('TRID') != lb.get('TRID'): issues.append((pi, f"TRID {la.get('TRID')} vs {lb.get('TRID')}"))
    ab = angle(b)
    if np.isnan(rot_r) != (ab is None): issues.append((pi, 'rotation presence'))
    elif ab is not None: worst['rot'] = max(worst['rot'], abs(np.angle(np.exp(1j*(ab - rot_r)))))
print(f"blocks compared: {ri} of {len(ref_flat)} reference blocks; {recov} recovery delay blocks (12 s each gap expected)")
print("worst differences:", {k: (f'{v:.2e}') for k, v in worst.items()})
print("issues:", issues[:10], '... total', len(issues))
