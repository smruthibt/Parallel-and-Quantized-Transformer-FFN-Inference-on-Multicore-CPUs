#!/bin/bash -l
# ARC batch job, submitted by scripts/arc/submit.sh (which sets partition, --exclusive, output).
# On one exclusive node: native build + tests (step 00), then the requested benchmark steps, all on
# the same node (decisions.md D-35). Arguments: step names (scripts/steps/<name>.sh).
# The remaining steps are skipped if any command in step 00 failed.
set -u
cd "${SLURM_SUBMIT_DIR:?run through sbatch}"
# Lmod's init reads unset variables (LD_PRELOAD on some nodes), so load modules without set -u
set +u
module load gnu12/12.4.0 openblas/0.3.21     # GCC 12.4 + OpenBLAS 0.3.21 (libgomp, D-38)
set -u
[[ -n ${OPENBLAS_DIR:-} ]] || { echo "module openblas/0.3.21 did not load"; exit 1; }
P=${SLURM_JOB_PARTITION:?}
export CXX=g++ CC=gcc                         # module GCC 12.4 for C++ and for STREAM (D-49)
# ARC's assembler (binutils 2.30) rejects AVX-VNNI ({vex} vpdpbusd), which GCC 12 emits when
# -march=native enables avxvnni (Zen 5). Then build without AVX-VNNI; AVX512-VNNI (EVEX vpdpbusd,
# same instruction) stays enabled (D-41).
if ! echo '{vex} vpdpbusd %ymm0,%ymm1,%ymm2' | as -o /dev/null - 2>/dev/null; then
  export ARCH="-march=native -mno-avxvnni"
fi
echo "ARCH=${ARCH:-(Makefile default)}"
export BUILD=build-$P STEP_SUFFIX=-$P         # per-partition build and results folders (D-36)
# Thread placement as in the midterm runs: one thread per core, spread over the node (D-35)
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE
# Midterm-tuned tile for this machine, used in step 03 part B (D-33)
case $P in
  rome)  export TILE_B=${TILE_B:-256} ;;
  turin) export TILE_B=${TILE_B:-48} ;;
esac
export SWEEP_THREADS=${SWEEP_THREADS:-1,8,16}
# Step 21 reads GPT-2 and WikiText-2 from the cache that scripts/arc/setup_python.sh filled on the login
# node; never download on a compute node (D-73)
export HF_HUB_OFFLINE=1

echo "job ${SLURM_JOB_ID} on $(hostname), partition $P, $(nproc) CPUs usable ($(taskset -cp $$))"
echo "modules: ${LOADEDMODULES:-}"
echo "steps: $*"
for s in "$@"; do
  if [[ $s != 00_build_and_tests && ! -x $BUILD/ffn_bench ]]; then
    echo "no $BUILD/ffn_bench: run 00_build_and_tests first"; exit 1
  fi
  echo "=== $s  start $(date '+%F %T')"
  if ! bash "scripts/steps/$s.sh"; then
    echo "step $s failed; stopping"
    exit 1
  fi
  echo "=== $s  end   $(date '+%F %T')"
  if [[ $s == 00_build_and_tests ]] && grep -q -- '-> exit [1-9]' "results/00_build_and_tests$STEP_SUFFIX/commands.txt"; then
    echo "a step 00 command failed (see results/00_build_and_tests$STEP_SUFFIX/commands.txt); stopping"
    exit 1
  fi
done
