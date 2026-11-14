#!/usr/bin/env bash
# Copy the project (source, scripts, midterm_ref, data/) from this machine to ARC.
# Build folders, results/ and the Python venv are not copied; ARC results come back with
# scripts/arc/fetch_results.sh. Nothing on ARC is deleted.
#   ARC_HOST (default arc.csc.ncsu.edu)   ARC_DIR (default Parallel_Project, relative to $HOME on ARC)
#   extra arguments are passed to rsync (e.g. -n for a dry run)
set -eu
cd "$(dirname "$0")/../.."
ARC_HOST=${ARC_HOST:-arc.csc.ncsu.edu}
ARC_DIR=${ARC_DIR:-Parallel_Project}
rsync -av "$@" \
  --exclude='/build/' --exclude='/build-*/' --exclude='/.venv/' --exclude='/results/' \
  --exclude='__pycache__/' --exclude='.DS_Store' \
  ./ "$ARC_HOST:$ARC_DIR/"
