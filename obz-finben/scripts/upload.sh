#!/usr/bin/env bash
# Optional: copy a results dir to S3 after each evaluation. Off unless FTFB_S3_URI is set, e.g.
#   export FTFB_S3_URI=s3://my-bucket/ft_finben   (and FTFB_S3_REGION=<region> if needed)
# Never fails the run: a failed upload only logs a warning, and results stay on local disk.
# Usage: scripts/upload.sh <local_dir> <sub-path under $FTFB_S3_URI>
set -uo pipefail
if [ -z "${FTFB_S3_URI:-}" ]; then echo "results in $1 (set FTFB_S3_URI to also copy them to S3)"; exit 0; fi
DEST="${FTFB_S3_URI%/}/$2"
REGION_ARG=(); [ -n "${FTFB_S3_REGION:-}" ] && REGION_ARG=(--region "$FTFB_S3_REGION")
if aws s3 sync "$1" "$DEST" --only-show-errors "${REGION_ARG[@]}"; then
  echo "uploaded $1 -> $DEST"
else
  echo "WARNING: upload to $DEST failed; results remain in $1"
fi
exit 0
