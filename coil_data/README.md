# coil_data

Gradient-coil lock-out tables used by `utils/grad_resonance.py` to check a
sequence's gradient spectrum against the scanner's mechanical and acoustic
resonances before conversion and deployment.

**The `.dat` files are not in this repository.** They are vendor system files
(some carry GE HealthCare confidentiality headers), so you need to copy them
from your own scanner. This README covers which files to get, where to put them
and how they are used.

---

## 1. Where the files live on the scanner (GE)

On the GE host (tested on MR30.1), the tables are in:

```
/srv/nfs/psd/etc/
```

There are two families:

| File | What it holds |
|---|---|
| `epiesp<COIL>.dat` | **Mechanical** resonance lock-outs: EPI echo spacings the product EPI refuses, per gradient axis |
| `greAcousticLimit.<COIL>.<MAGNET>.dat` | **Acoustic** lock-outs: TR ranges refused for 2D/3D FIESTA (bSSFP) |
| `greAcousticLimitEsp[.<COIL>].dat` | **Acoustic** lock-outs: echo spacings refused for multi-echo GRE (SWAN) |

These files ship with the software release. They are not site calibrations, so
every scanner on the same release has identical copies. A newer release may add
tables for newer coils.

## 2. Which files to copy

Find your gradient coil type first. `prep_pge2.py` already stores one per site
(`"coil"` in the site config). To check on the scanner:

```
grep -i -E "gcoil|gradcoil|coiltype" /w/config/MRconfig.cfg
```

Then copy the files for that coil into `coil_data/ge/<coil>/` (lower-case folder name):

| `coil` | Files to copy | Notes |
|---|---|---|
| `hrmw` | `epiespHRMw.dat`, `greAcousticLimit.HRMW.*.dat` (G3, LCC, ARES), `greAcousticLimitEsp.dat` | e.g. SIGNA Premier / Architect class |
| `xrmw` | `epiespW.dat`, `epiesp.dat` | **Provisional.** No XRMW-specific table exists; see §5 |
| `hrmb` | `epiespHRMb.dat` | |
| `hrmb_uhp` | `epiespHRMbUHP.dat` | |
| `hrmb_7t` | `epiespHRMb.dat`, `greAcousticLimit.HRMB.7T.dat` | |
| `irmw` | `epiespIRMw.dat` | |
| `jxg` | `epiespJXg.dat` | |
| `vrmw` | `epiespVRMw.dat` | |
| `magnus` | `epiespMAGNUS.dat`, `greAcousticLimit.MAGNUS.*.dat`, `greAcousticLimitEsp.MAGNUS.dat` | head-only gradient |
| `zrmw` | `epiespZRMw.1.5T.dat`, `greAcousticLimit.ZRMW.1.5T.dat`, `greAcousticLimitEsp.ZRMW.1.5T.dat` | 1.5T |

The mapping is `_COIL_FILES` in `utils/grad_resonance.py`. Add an entry there for any other coil.

Expected layout:

```
coil_data/
└── ge/
    ├── hrmw/
    │   ├── epiespHRMw.dat
    │   ├── greAcousticLimit.HRMW.ARES.dat
    │   ├── greAcousticLimit.HRMW.G3.dat
    │   ├── greAcousticLimit.HRMW.LCC.dat
    │   └── greAcousticLimitEsp.dat
    └── xrmw/
        ├── epiesp.dat
        └── epiespW.dat
```

## 3. Copying them off the scanner

From your workstation, if you can reach the scanner host directly:

```bash
mkdir -p coil_data/ge/hrmw
scp '<scanner>:/srv/nfs/psd/etc/{epiespHRMw,greAcousticLimit.HRMW.*,greAcousticLimitEsp}.dat' coil_data/ge/hrmw/
```

Things that commonly go wrong:

- **Quote the remote path.** Otherwise your local shell (zsh on macOS) expands
  the `*` locally and stops with `no matches found`.
- **The scanner's `sdc` shell is tcsh.** Bash syntax (`for ... do ... done`,
  `2>/dev/null`) fails there. Type `bash` first, or use tcsh syntax.
- **No direct route?** If your `ssh <scanner>` alias logs in through a gateway
  with a nested `ssh` (you'll see two "Connection closed" lines on logout), scp
  will land on the gateway, not the scanner. Copy the files to a machine you can
  reach first (from the scanner: `scp /srv/nfs/psd/etc/epiesp*.dat <you>@<gateway>:~/gradlimits/`),
  then copy them from there, following your site's rules for moving files off the scanner.

## 4. How the tables are read

Lines starting with `#` are comments. The last number in each file is a
checksum and is ignored.

**`epiesp*.dat`**: three sections in X, Y, Z order. Each has a count `N`, then
`N` rows of:

```
ESP_min_us  ESP_max_us  G_threshold_Gcm
```

- Frequency band = `1 / (2 * ESP)`, as stated in the file headers.
- `G_threshold = 0`: always locked out. `> 0`: locked out only above that
  amplitude (1 G/cm = 10 mT/m).

**`greAcousticLimit.*.dat`**: count `N`, then `N` rows of `TR_min_us TR_max_us dTR`.
Read as a fundamental frequency of `1 / TR`, applied to all axes.

**`greAcousticLimitEsp*.dat`**: count `N`, then `N` rows of `ESP_min_us ESP_max_us`.
Read as `1 / (2 * ESP)`, applied to all axes.

The `1/TR` reading of the acoustic files is inferred, not documented. For HRMW
the TR table and the ESP table both land on about 270–320 Hz, which suggests
it's right.

## 5. Known gaps

- **XRMW (e.g. MR750w):** `/srv/nfs/psd/etc` has no XRMW-specific table, and
  it's unconfirmed which file the product EPI falls back to. The checker uses
  the union of `epiespW.dat` (generic wide-bore, shared by VRMw/W_MP) and
  `epiesp.dat` (generic default), and prints a note. To confirm, search the
  EPI PSD binary on that scanner for the table name, e.g.
  `strings <epi psd executable> | grep -i epiesp`.
- **Siemens:** `grad_resonance.py` doesn't read Siemens files yet. The
  equivalent information (acoustic resonance frequencies and bandwidths) is in
  the gradient system `.asc` files (e.g. `MP_GPA_K2309_2250V_951A_*.asc`) kept in
  `coil_data/siemens/`, and PyPulseq's `pypulseq.utils.siemens.asc_to_hw` reads
  them.

## 6. Using the check

Automatically: in `continuous_spiral.py` with `FLAG_GE = True`, the check runs
after the timing check for every sequence. The coil comes from the `SITE`
entry in `prep_pge2.py`.

| Flag | Effect |
|---|---|
| `FLAG_RESONANCE_CHECK` | Run the check (default `True`) |
| `FLAG_RESONANCE_PLOT` | Show the spectrum plot (a PNG `<seq_name>_resonance.png` is always saved next to the `.seq`) |
| `FLAG_RESONANCE_STRICT` | Raise instead of converting/deploying on `FAIL` |

The result is also written to the `.seq` header as `ResonanceCheck <coil>:<status>`.

Standalone, on any `.seq`:

```python
import pypulseq as pp
from utils import grad_resonance

system = pp.Opts(grad_raster_time=4e-6, rf_raster_time=2e-6,
                 adc_raster_time=2e-6, block_duration_raster=4e-6)  # GE rasters
seq = pp.Sequence(system=system)
seq.read("sequences/ge/my_sequence.seq")

rep = grad_resonance.check_and_report(seq, "hrmw", coil_data_dir="coil_data/ge",
                                      plot=True)
# Readout only, finer time resolution:
# grad_resonance.check_and_report(seq, "hrmw", time_range=[t0, t0 + TR], window_width=0.01)
```

Read the sequence with the GE rasters. With the default 10 µs raster the
waveforms are wrong.

## 7. Reading the report

```
[resonance] GE coil HRMW  |  orientation check: any  |  overall: WARN
  kind       axis      band [Hz] from                     peak@Hz equiv mT/m x floor status
  mechanical X       578-613    ESP 816-865 us, >1.6 G/cm     607       5.89     4.0   WARN
```

- **equiv mT/m**: in-band spectral peak, expressed as the amplitude of a steady
  sinusoid that gives the same spectral line. Comparable to GE's G/cm thresholds.
- **x floor**: that value divided by the sequence's median level above 150 Hz.
  About 1 means the band just sits on the background level; well above 1 means there's a real peak in the band.
- **status**:
  - Amplitude-gated band (`>x G/cm`): `GATED` if the sequence never reaches the
    threshold, `FAIL` if the in-band amplitude reaches it, otherwise `WARN`/`OK`.
  - Always-locked band: `FAIL` ≥ 5 mT/m, `WARN` ≥ 2 mT/m (adjustable with
    `fail_mTm` / `warn_mTm`). **These two values are judgement calls, not GE values.**
  - Acoustic bands: `WARN` at most (noise, not hardware), unless `acoustic_fail=True`.
- **Orientation**: by default (`orientation="any"`) the x/y/z combined spectrum
  is checked against every axis's bands. The combined spectrum doesn't change
  with the prescription angle, so the result holds for oblique and
  double-oblique slices. `orientation="logical"` maps x→X etc. and is only
  exact for an unrotated axial prescription.

Treat a band as a real problem when **both** `equiv mT/m` and `x floor` are
high. A spiral is broadband, so a modest `WARN` sitting on the background level
is expected.

Limitations: the default 50 ms window gives about 40 Hz frequency resolution,
so bands narrower than that also pick up energy from neighbouring frequencies.
A short readout burst inside a long TR is averaged over the window, so its
instantaneous amplitude is underestimated. Use `time_range` and a shorter
`window_width` to look at the readout alone.

## 8. Keeping the tables out of git

`.gitignore` already excludes the vendor files and keeps this README:

```
/coil_data/siemens/*
/coil_data/ge/*
```

Keep any new vendor files under those folders.
