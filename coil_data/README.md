# coil_data

Scanner gradient-resonance files used by `utils/grad_resonance.py` to check a
sequence's gradient spectrum against the coil's forbidden frequencies. The files
are vendor system files and are git-ignored, so copy them from your own scanner.

## What to get

**GE**: from `/srv/nfs/psd/etc/` on the scanner host, into `ge/<coil>/`.
The coil comes from the `"coil"` field in the site config in `utils/prep_pge2.py`.

| coil | files |
|---|---|
| `hrmw` | `epiespHRMw.dat`, `greAcousticLimit.HRMW.*.dat`, `greAcousticLimitEsp.dat` |
| `xrmw` | `epiespW.dat`, `epiesp.dat` (provisional: no XRMW-specific table exists) |
| others | see `_COIL_FILES` in `utils/grad_resonance.py` |

**Siemens**: the gradient-system `.asc` for your coil (e.g.
`MP_GPA_K2309_2250V_951A_AS82.asc`), into `siemens/`. The forbidden bands are
the `asGPAParameters[i].sGCParameters.aflAcousticResonanceFrequency` /
`...Bandwidth` entries, the same ones seqeyes reads.

```
coil_data/
├── ge/
│   ├── hrmw/   epiespHRMw.dat, greAcousticLimit.HRMW.{G3,LCC,ARES}.dat, greAcousticLimitEsp.dat
│   └── xrmw/   epiespW.dat, epiesp.dat
└── siemens/    MP_GPA_*_<coil>.asc
```

## Usage

`continuous_spiral.py` runs the check after the timing check:

- `FLAG_RESONANCE_CHECK`: run it (GE coil from `SITE`; Siemens needs `SIEMENS_ASC_FILE`)
- `FLAG_RESONANCE_PLOT`: show the plot (`<seq_name>_resonance.png` is always saved)
- `FLAG_RESONANCE_STRICT`: raise instead of converting/deploying on `FAIL`

Standalone:

```python
from utils import grad_resonance
grad_resonance.check_and_report(seq, "hrmw", coil_data_dir="coil_data/ge")             # GE
grad_resonance.check_and_report(seq, asc_file="coil_data/siemens/MP_GPA_..._AS82.asc")  # Siemens
```

Read GE `.seq` files with the GE rasters (`grad_raster_time=4e-6`, etc.).

## Reading the report

- **equiv G/cm**: in-band spectral peak, as the amplitude of a steady sinusoid
  that would give the same spectral line. In G/cm, so it compares directly with
  GE's `>x G/cm` thresholds (`unit="mT/m"` to switch; 1 G/cm = 10 mT/m).
- **x floor**: that value divided by the median level above 150 Hz. About 1 means
  the band just sits on the background level; well above 1 means there's a real peak in the band.
- **status**: `FAIL` at ≥ 0.5 G/cm, or at GE's own threshold for bands that have
  one (`>x G/cm`); `WARN` at ≥ 0.2 G/cm; `GATED` if the sequence never reaches
  GE's threshold. The 0.2/0.5 G/cm values are judgement calls (set in mT/m: `warn_mTm=2`, `fail_mTm=5`).
  Acoustic (noise) bands are reported as `INFO` and don't affect the overall
  status (`acoustic="warn"` or `"fail"` to change that).

The default check compares the combined x/y/z spectrum against all axes' bands,
so it holds for any slice orientation.
