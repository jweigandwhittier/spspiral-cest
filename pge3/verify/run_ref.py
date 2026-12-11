"""Run continuous_spiral.py's GE path without MATLAB, seqeyes or the rotext build.

Usage, in a scratch copy of the repo (it writes sequences/ge/*.seq and rot.npy there):
    python pge3/verify/run_ref.py FLAG_GENERIC=False [NAME=value ...]
NAME=value overrides a module-level assignment, e.g. FLAG_SPSP_EXC=True spsp_exc_tbw=3.0
EXC_MAX_SLEW=110. Rotation events are recorded to rot.npy and left out of the written .seq.
"""
import sys, types, re, numpy as np, pypulseq as pp
from types import SimpleNamespace as NS
# stubs
for name in ("seqeyes", "matlab", "matlab.engine", "roipoly", "utils.read_dicom"):
    m = types.ModuleType(name); sys.modules[name] = m
sys.modules["seqeyes"].seqeyes = lambda *a, **k: None
class Eng:
    def __getattr__(self, n): return lambda *a, **k: None
sys.modules["matlab.engine"].start_matlab = lambda *a, **k: Eng()
sys.modules["matlab"].engine = sys.modules["matlab.engine"]
# rotext stub: a rotation event is recorded and stripped from the block
ROT = []
pp.make_rotation = lambda theta: NS(type="rot_stub", theta=float(theta))
_add = pp.Sequence.add_block
def add_block(self, *args):
    rot = [a for a in args if getattr(a, "type", None) == "rot_stub"]
    ROT.append(rot[0].theta if rot else None)
    return _add(self, *[a for a in args if getattr(a, "type", None) != "rot_stub"])
pp.Sequence.add_block = add_block
src = open("continuous_spiral.py").read()
for k, v in dict(FLAG_SEQEYES="False", FLAG_DEPLOY="False", FLAG_PLOT="False",
                 FLAG_SPSP_EXC_VERIFY="False", FLAG_SPSP_EXC_VERIFY_PLOT="False").items():
    src = re.sub(rf"^{k} = .*$", f"{k} = {v}", src, flags=re.M)
for k, v in [a.split("=", 1) for a in sys.argv[1:]]:       # overrides, e.g. FLAG_SPSP_EXC=True
    src = re.sub(rf"^{k} = .*$", f"{k} = {v}", src, flags=re.M)
g = {"__name__": "__main__", "__file__": "continuous_spiral.py"}
exec(compile(src, "continuous_spiral.py", "exec"), g)
np.save("rot.npy", np.array([np.nan if r is None else r for r in ROT]))
