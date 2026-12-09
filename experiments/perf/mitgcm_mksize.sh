#!/usr/bin/env bash
# Generate MITgcm SIZE.h for an N x N x 90 square benchmark grid with nPx x nPy MPI ranks.
#
#   mitgcm_mksize.sh N NPX NPY OUT_SIZE_H
#
# Both nPx and nPy must divide N evenly so every subdomain has the same tile size (OLx=OLy=4, Nr=90).
set -euo pipefail
usage() { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[ $# -eq 4 ] || { usage >&2; exit 64; }

N=$1; nPx=$2; nPy=$3; out=$4
sNx=$((N / nPx)); sNy=$((N / nPy))
[ $((sNx * nPx)) -eq "$N" ] || { echo "nPx=$nPx does not divide N=$N" >&2; exit 1; }
[ $((sNy * nPy)) -eq "$N" ] || { echo "nPy=$nPy does not divide N=$N" >&2; exit 1; }
cat > "$out" <<SIZEEOF
C     SIZE.h for N=$N nPx=$nPx nPy=$nPy ($((nPx * nPy)) ranks), tile ${sNx}x${sNy}, Nr=90
      INTEGER sNx
      INTEGER sNy
      INTEGER OLx
      INTEGER OLy
      INTEGER nSx
      INTEGER nSy
      INTEGER nPx
      INTEGER nPy
      INTEGER Nx
      INTEGER Ny
      INTEGER Nr
      PARAMETER (
     &           sNx = $(printf '%4d' "$sNx"),
     &           sNy = $(printf '%4d' "$sNy"),
     &           OLx =    4,
     &           OLy =    4,
     &           nSx =    1,
     &           nSy =    1,
     &           nPx = $(printf '%4d' "$nPx"),
     &           nPy = $(printf '%4d' "$nPy"),
     &           Nx  = sNx*nSx*nPx,
     &           Ny  = sNy*nSy*nPy,
     &           Nr  =   90)

      INTEGER MAX_OLX
      INTEGER MAX_OLY
      PARAMETER ( MAX_OLX = OLx,
     &            MAX_OLY = OLy )
SIZEEOF
