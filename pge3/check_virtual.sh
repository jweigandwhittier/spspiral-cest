#!/usr/bin/env bash
#
# Play a pge3 protocol on pulserver's virtual scanner and reconstruct it with the online
# plugin, as the scanner would, before taking it to a scanner.
#
#   bash pge3/check_virtual.sh <protocol.seq> [recon.py] [limits.txt]
#
# Needs `pip install pulserver` (Python >= 3.10, numpy >= 2: use its own environment, not the
# numpy<2 spspiral-cest one). Writes pge3/check/<name>/: raw.h5 (the series as streamed),
# store/ (the imported design), dicom/ (the images the scanner database would receive).
#
# The virtual scanner imports and checks the .seq under the limits file and plays it on a
# vial phantom with no exchange pools, so MTRasym is ~0 there; the check is that the
# protocol imports, plays, and reconstructs into every expected series. PNS, acoustic and
# SAR use the scanner's own models and are only checked on the scanner at predownload.
#
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '3,6p' "$0"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
SEQ=$1
RECON=${2:-$HERE/recon_spspiral_cest.py}
LIMITS=${3:-$HERE/limits_premier.txt}
NAME=$(basename "$SEQ" .seq)
OUT=$HERE/check/$NAME

command -v pulserver >/dev/null || { echo "pulserver not found: pip install pulserver"; exit 1; }
rm -rf "$OUT/store" "$OUT/dicom" "$OUT/raw.h5"      # the scan appends to an existing MRD file
mkdir -p "$OUT"

echo "== scan $SEQ on the virtual scanner ($(basename "$LIMITS"))"
if ! pulserver scan --seq "$SEQ" --limits "$LIMITS" --store "$OUT/store" --mrd "$OUT/raw.h5" \
        > "$OUT/scan.log" 2> "$OUT/scan_clock.log"; then
    echo "REFUSED:"
    cat "$OUT/scan.log" "$OUT/scan_clock.log" | grep -vE "^ *[0-9.]+ s of [0-9.]+ s$|^preparing$" | tail -5
    exit 1
fi
head -3 "$OUT/scan.log"

echo "== reconstruct with $(basename "$RECON")"
pulserver replay "$OUT/raw.h5" --plugin "$RECON" --store "$OUT/store" --output "$OUT/dicom" --dicom \
    > "$OUT/recon.log" 2>&1 || { echo "RECONSTRUCTION FAILED:"; grep -v check_sigma "$OUT/recon.log" | tail -20; exit 1; }
grep -v check_sigma "$OUT/recon.log" | tail -5 || true

echo "== series written to $OUT/dicom"
ls "$OUT/dicom" | sed -E 's/_[0-9]+\.dcm$//' | sort | uniq -c
