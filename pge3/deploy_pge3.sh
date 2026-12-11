#!/usr/bin/env bash
#
# Deploy a pge3 protocol and its online reconstruction to a scanner running pulserver.
#
#   bash pge3/deploy_pge3.sh <site> <index> <protocol.seq> [recon.py] [--force]
#
#   bash pge3/deploy_pge3.sh mysite 50 pge3/sequences/spspiral_mtrasym_spspexc.seq
#   bash pge3/deploy_pge3.sh mysite 52 pge3/sequences/spspiral_zspec.seq
#
# <site> is an alias from pge3/sites.conf (gitignored; start from sites.example.conf),
# or any ssh target.
#
# File mode (pulserver manual, Plugin deployment): the .seq goes to
#   /export/home/sdc/pulserver/sequences/src/<name>.seq, linked as sequences/sequence<index>.seq
# and the reconstruction to
#   /export/home/sdc/pulserver/recon/src/<name>.py,  linked as recon/recon<index>.py
# Nothing is restarted. On the console: PSD 'pulserver', opuser0 = <index>.
#
# Indices below 50 belong to pulserver's shipped plugins. An index already linked to another
# file is refused unless --force. The pge2 files, entry numbers and pulseq_scans.list of
# utils/prep_pge2.py are not touched.
#
# Two-hop sites (a jump host in sites.conf) use ssh ProxyJump through that proxy;
# if a proxy refuses forwarding, set PGE3_SSH / PGE3_SCP to commands that reach the scanner.
#
set -euo pipefail

usage() { sed -n '3,11p' "$0"; exit 1; }
[[ $# -ge 3 ]] || usage
SITE=$1; INDEX=$2; SEQ=$3; shift 3
RECON="$(dirname "$0")/recon_spspiral_cest.py"
FORCE=0
for arg in "$@"; do
    case $arg in
        --force) FORCE=1 ;;
        *.py) RECON=$arg ;;
        *) echo "unknown argument: $arg"; usage ;;
    esac
done

HOST=$SITE; JUMP=""                                   # default: <site> is an ssh target
SITES_FILE="$(dirname "$0")/sites.conf"
if [[ -f "$SITES_FILE" ]]; then                       # lines: <alias> <ssh target> [jump host]
    while read -r alias target jump _; do
        [[ -z "${alias:-}" || "$alias" == \#* ]] && continue
        if [[ "$alias" == "$SITE" ]]; then HOST=$target; JUMP=${jump:-}; break; fi
    done < "$SITES_FILE"
fi
[[ "$INDEX" =~ ^[0-9]+$ ]] || { echo "index must be a number"; exit 1; }
(( INDEX >= 50 )) || { echo "use an index >= 50: lower ones are pulserver's shipped plugins"; exit 1; }
[[ -f "$SEQ" ]] || { echo "no such file: $SEQ"; exit 1; }
[[ -f "$RECON" ]] || { echo "no such file: $RECON"; exit 1; }

ROOT=/export/home/sdc/pulserver
SEQ_NAME=$(basename "$SEQ")
RECON_NAME=$(basename "$RECON")
SOCKET="/tmp/pge3_deploy_$$"
JOPT=(); [[ -n "$JUMP" ]] && JOPT=(-J "$JUMP")
SSH=(${PGE3_SSH:-ssh} -S "$SOCKET")
SCP=(${PGE3_SCP:-scp} -o "ControlPath=$SOCKET")

echo "Opening a connection to $HOST${JUMP:+ via $JUMP}..."
ssh -M -S "$SOCKET" -f -N ${JOPT[@]+"${JOPT[@]}"} "$HOST"
trap 'ssh -S "$SOCKET" -O exit "$HOST" 2>/dev/null || true' EXIT

"${SSH[@]}" "$HOST" "test -d $ROOT/sequences && test -d $ROOT/recon" || {
    echo "$ROOT not found on $HOST: install the pulserver release archive first"; exit 1; }

check_link() {   # refuse to repoint an index at another file
    local link=$1 want=$2 current
    current=$("${SSH[@]}" "$HOST" "readlink $link 2>/dev/null || true")
    if [[ -n "$current" && "$current" != "$want" && $FORCE -eq 0 ]]; then
        echo "$link already points to $current; pick another index or pass --force"; exit 1
    fi
}
check_link "$ROOT/sequences/sequence$INDEX.seq" "src/$SEQ_NAME"
check_link "$ROOT/recon/recon$INDEX.py" "src/$RECON_NAME"

"${SSH[@]}" "$HOST" "mkdir -p $ROOT/sequences/src $ROOT/recon/src"
"${SCP[@]}" "$SEQ" "$HOST:$ROOT/sequences/src/$SEQ_NAME"
"${SCP[@]}" "$RECON" "$HOST:$ROOT/recon/src/$RECON_NAME"
"${SSH[@]}" "$HOST" "ln -sfn src/$SEQ_NAME $ROOT/sequences/sequence$INDEX.seq && \
                     ln -sfn src/$RECON_NAME $ROOT/recon/recon$INDEX.py"

echo "Checking the reconstruction's imports in EnvPulserver..."
"${SSH[@]}" "$HOST" "$ROOT/bin/EnvPulserver/bin/pulserver site check --plugin $ROOT/recon/recon$INDEX.py" \
    || echo "WARNING: the import check failed; see above (the recon would fail at the scan's end)"

echo
echo "Deployed to $HOST: sequence$INDEX.seq -> $SEQ_NAME, recon$INDEX.py -> $RECON_NAME"
echo "Console: PSD 'pulserver', opuser0 = $INDEX"
