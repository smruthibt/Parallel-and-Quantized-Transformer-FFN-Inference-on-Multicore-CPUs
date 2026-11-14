#!/usr/bin/env bash
# Copy ARC results back into results/: the per-partition step folders (results/<step>-<partition>/)
# and results/slurm/ (job logs, submissions.txt). ARC folder names carry the partition suffix, so
# local (Mac) folders are never overwritten; nothing is deleted on either side.
#   ARC_HOST (default arc.csc.ncsu.edu)   ARC_DIR (default Parallel_Project)
set -eu
cd "$(dirname "$0")/../.."
ARC_HOST=${ARC_HOST:-arc.csc.ncsu.edu}
ARC_DIR=${ARC_DIR:-Parallel_Project}
rsync -av "$@" "$ARC_HOST:$ARC_DIR/results/" results/
