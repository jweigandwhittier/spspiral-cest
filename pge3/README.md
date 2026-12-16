# spspiral-cest on pge3 (pulserver)

pulserver plays a `.seq` directly (file mode), so the pge2 steps — MATLAB conversion to
`.pge`, `pge<N>.entry` files, `pulseq_scans.list` — are not needed. It also streams every
readout to a Python reconstruction on the scanner's reconstruction computer, enriched with
the trajectory from the `.seq`, and sends the images back to the database as DICOM.

This folder adds that path next to the pge2 one. No existing file of the repository is
changed, and the pge2 deploy keeps working.

| File | What it does |
|---|---|
| `make_pge3_protocol.py` | Merges the per-offset GE `.seq` files from `continuous_spiral.py` into **one** labelled protocol: one series and one raw file for a whole MTRasym set or Z-spectrum |
| `recon_spspiral_cest.py` | Online reconstruction: an image per offset as each finishes, then Z, MTRasym, B0 and B0-corrected MTRasym, plus a Z-spectrum plot |
| `check_virtual.sh` | Plays a protocol on pulserver's virtual scanner and runs the recon on it, before you take it to a scanner |
| `deploy_pge3.sh` | Copies a protocol and the recon to a scanner and links them at an index |
| `limits_premier.txt`, `limits_mr750w.txt` | Gradient limits for the virtual check (UCSF Premier, Berkeley MR750w) |

## Workflow

```bash
# 0. once: an environment for pulserver (numpy >= 2, so not the spspiral-cest one)
conda create -n pulserver python=3.11 && conda activate pulserver && pip install pulserver

# 1. per-offset GE .seq files, as before: continuous_spiral.py with FLAG_GE = True
#    (FLAG_ZSPEC for the sweep). It still runs the pge2 conversion; pge3 ignores the .pge.

# 2. one labelled protocol (from the repo root)
python pge3/make_pge3_protocol.py --preset mtrasym_spspexc        # 75, +2, -2 ppm, SPSP excitation
python pge3/make_pge3_protocol.py --preset zspec --recovery 12     # M0 + the -10..+10 ppm sweep

# 3. play it on the virtual scanner and reconstruct (UCSF Premier limits by default)
bash pge3/check_virtual.sh pge3/sequences/spspiral_mtrasym_spspexc.seq

# 4. deploy at an index >= 50 (site aliases in pge3/sites.conf, see sites.example.conf)
bash pge3/deploy_pge3.sh mysite 50 pge3/sequences/spspiral_mtrasym_spspexc.seq

# 5. scan: PSD "pulserver", opuser0 = 50
```

Presets: `mtrasym`, `mtrasym_spspexc`, `mtrasym_binom_tematch`, `zspec`. Any other set:
`--name my_set --offsets 75 3.5 -3.5 --pattern "sequences/ge/continuous_spiral_gauss_{off}_ppm_spspexc_ge.seq"`.

## Server mode: `spiral_cest.py` (console-editable CEST)

`continuous_spiral.py`'s GE sequence, built at prescription time by a sequence plugin
(`sequences/sequence<N>.py`, N >= 50, selected as the PSD `pulserver<N>`) and merged the way
`make_pge3_protocol.py` merges the per-offset files. It uses `utils/vds.py` and
`utils/spsp_exc.py` (copied beside it into `sequences/src/`) and standard pypulseq for every
event, so with the same parameters every block equals the GE `.seq` files `continuous_spiral.py`
writes (checked block by block with `verify/compare_ref.py`). The module docstring lists every
difference (D1-D10); the main ones:

* No `pislquant` TRs: pulserver's auto-prescan sets the receive gain, so every offset starts
  straight with its saturated train, as on Siemens. (`continuous_spiral.py` still writes 4 per
  offset in its GE files, so `verify/compare_ref.py` now differs there.)
* The 3-axis CEST spoiler is capped at the limit the scanner hands an oblique plane.
* Rasters and dead times are the scanner's (the same values as `system_ge`).

| User CV | Entry |
|---|---|
| user20-21 | sat peak B1 [uT] (`b1p`), pulse duration (`tp`) |
| user22 | single offset [ppm], used by offset table 4 |
| user23 | recon display peak: the stored value of the first offset image's 99th percentile (series 0 and cine; maps unaffected) |
| user24 | offset table: 0 = `offsets_ppm`, 1 = +/-3.5 ppm, 2 = both, 3 = `zspec_offsets_ppm`, 4 = single offset (user22; no 75 ppm reference, offset image only) |
| user25-26 | time per offset (`seq_dur`), recovery between offsets |
| user27 | excitation: 0 sinc, 1 binomial SPSP, 2 SLR SPSP, 3 pypulseqpp SPSP, 4 TE-matched sub-pulse |
| user28-29 | recon self-gating on/off, approximate heart rate [bpm] |

Standard fields: flip, FOV, matrix (`nx`), shots (`n_interleaves`), slice thickness.

## Retrospective cardiac self-gating (recon)

`CestSelfGating=1` gates each offset's train on its own, as `recon_core.py` steps 3-5 do:
coil-wise navigator from the spiral centre, golden-angle harmonics removed, PCA, PC chosen
within `CestHeartRateBpm` +/- `CestHRTolBpm`, band-pass, Hilbert phase, `CestCardiacBins`
bins. It adds series 6 (cine per offset) and 7 (gating QC plot per offset). `CestGatedMapsBin`
(-1 = all TRs) picks the bin the CEST maps use. Bin 0 is the navigator peak, not the R wave.
File mode: `make_pge3_protocol.py ... --recon CestSelfGating=1 CestHeartRateBpm=65`; the
recon takes the gating rate from the `TR` definition, which the builder now lists.

## Testing the plugin (`test_plugin.py`)

In an environment with the scanner's versions (pulserver 0.4.22, pypulseqpp 0.0.68,
pypulseq 1.5.0.post1, sigpy 0.1.27; bartorch 0.0.49 is the newest with a macOS arm64 wheel and
satisfies pulserver 0.4.22), from the repository root:

    conda create -n pge3 python=3.13 -y && conda activate pge3
    pip install "pulserver==0.4.22" "pypulseqpp==0.0.68" "bartorch==0.0.49" "pypulseq==1.5.0.post1" "sigpy==0.1.27" matplotlib seqeyes
    python pge3/test_plugin.py --exc 1 --time-per-offset 4 --recovery 2 [--scan]

It designs and checks the plugin as predownload does, exports `design.seq` for SeqEyes, runs
`pulserver validate`, writes pulserver's segmentation (`ir_summary.json`) and playout plots of
the scan and the gain prescan, and with `--scan` runs the virtual scanner and the recon.
Output: `pge3/test_out/<name>/`.

## What the protocol builder adds

Every block of the source files is copied unchanged (RF, gradients, rotation events, TRID
segments). It adds:

- labels on each ADC block: `SET` = offset index, `LIN` = TR index, `DUMMYSCAN` = 1 on the
  `pislquant` gain-calibration TRs (pulserver runs its own gain calibration, so these are
  only dummy TRs now, and the recon drops them; server mode plays none);
- a recovery delay before every offset but the first. The default, 12 s (5 × T1 of 2.4 s), is
  what the combined Siemens ZSPEC sequence uses. The `zspec` preset then takes about 25 min;
  each offset's 12 s train reaches steady state on its own, so `--recovery` can be shortened;
- definitions: `Matrix`, `Offsets_ppm`, and `ReconParameters`, which pulserver copies into the
  MRD header for the recon.

## What the scanner database receives

| Series | Content |
|---|---|
| 0 | one magnitude image per offset, acquisition order |
| 1 | Z = S/S_ref [%], saturated offsets ascending (S_ref: M0 at 75 ppm; the ±10 ppm mean on a Z-spectrum, as `NORM_REF = 'far'`) |
| 2 | MTRasym = Z(−X) − Z(+X) [%] for each ±X pair, uncorrected |
| 3 | B0 [Hz] from the water dip (Z-spectrum protocols) |
| 4 | B0-corrected MTRasym at 2 and 3.5 ppm (Z-spectrum protocols) |
| 5 | plot: mask-mean Z-spectrum and MTRasym (secondary capture) |

Each offset image is the density-compensated adjoint over all TRs of that offset, as in
`recon_zspec_example.py`, with coils combined by nlinv sensitivities. It is reconstructed as
soon as the offset's last readout arrives, while the next offset is acquired. B0 is a
per-voxel parabola through the 5 offsets around the minimum within ±1.5 ppm, then a 3×3
mean. Where fat dominates the voxel this B0 is not meaningful. A Z-spectrum series also
leaves its B0 map in the exam, where `recon_rnoe_mrf.py` can use it (`MRFB0Source=exam`).

Recon settings travel in the `.seq`:
`--recon CestMTRasymPpm="2 3.5" CestNormRef=m0 CestBurnInTRs=20 CestMaskFraction=0.08`
(see the plugin's docstring). Per-vial or AHA-segment ROI analysis, cine binning and the
two-step Lorentzian fit stay offline: the kept MRD file in
`/export/home1/pulserver_data/Exam<N>/Series<M>/` replays with
`pulserver replay mrd_*.h5 --plugin pge3/recon_spspiral_cest.py --design sequence.seq`.

## Checked here, and not yet

Checked on pulserver 0.4.63's virtual scanner with your GE `.seq` files: the protocols
import, play and split into one unit per offset. Images match pulserver's own NUFFT
reconstruction of the same data, every series reaches DICOM, and B0 comes out ≈ 0 Hz on the
(field-free) phantom. The phantom has no exchange pools, so the CEST values themselves
are untested.

Not checked: a real scanner. Before scanning people:

- **Software release.** The pge3 archives are built for MR30.1, MR30.2 and MR31.0 only, and
  the installer refuses any other release; check `getver` on each scanner.
- **SPSP excitation on the MR750w.** `continuous_spiral.py` now designs it as the plugin does,
  on both vendors: binomial at 110 T/m/s and TBW 3.0, SLR at 115 T/m/s
  (`EXC_MAX_SLEW_BY_MODE`), under the 750w's 120 T/m/s. Files written before that change used
  130 T/m/s (binomial TBW 3.5), which the 750w refuses (imported files are never redesigned):
  regenerate them. `bash pge3/check_virtual.sh <spspexc protocol> "" pge3/limits_mr750w.txt`
  checks a file.
- PNS, SAR, gradient heating and acoustics run on the scanner at predownload, against its
  own models. The virtual check covers amplitude, slew and timing only. Read the first
  scan's `psd.log` for `no PNS model` / `NOT FOUND`, as the pulserver manual says.
- `NextSequence` chains are not used: one merged file avoids the question of where chain
  members must live on the scanner.
