#!/usr/bin/env bash
# Submit one exclusive single-node ARC job per partition; each job runs the given steps in order on
# its node (decisions.md D-35). Run on the ARC login node:
#   scripts/arc/submit.sh "rome turin" 00_build_and_tests 02_decomposition 03_midterm_fp32
# TIME (default 02:00:00) sets the wall limit; NODELIST (optional) pins the node. Each sbatch command line and the job id it returned
# are appended to results/slurm/submissions.txt; job output goes to results/slurm/ffn-<p>-<id>.out.
set -eu
cd "$(dirname "$0")/../.."
[[ $# -ge 2 ]] || { echo "usage: $0 \"<partition> ...\" <step> [<step> ...]" >&2; exit 2; }
PARTS=$1; shift
for s in "$@"; do
  [[ -f scripts/steps/$s.sh ]] || { echo "no such step: scripts/steps/$s.sh" >&2; exit 2; }
done
mkdir -p results/slurm
for p in $PARTS; do
  args=(--parsable --partition="$p" --nodes=1 --ntasks=1 --exclusive --mem=0
        --time="${TIME:-02:00:00}" --job-name="ffn-$p" --output="results/slurm/%x-%j.out")
  # c33 (rome partition, A100 node) was excluded by the midterm harness as well (D-35)
  [[ $p == rome ]] && args+=(--exclude=c33)
  # NODELIST pins the node, e.g. to the one an earlier step measured (step 21 uses step 20's timings, D-72)
  [[ -n ${NODELIST:-} ]] && args+=(--nodelist="$NODELIST")
  id=$(sbatch "${args[@]}" scripts/arc/job.sbatch "$@")
  { printf '%s  job %s  $ sbatch' "$(date '+%F %T')" "$id"
    printf ' %q' "${args[@]}" scripts/arc/job.sbatch "$@"; printf '\n'; } >> results/slurm/submissions.txt
  echo "submitted $p: job $id"
done
