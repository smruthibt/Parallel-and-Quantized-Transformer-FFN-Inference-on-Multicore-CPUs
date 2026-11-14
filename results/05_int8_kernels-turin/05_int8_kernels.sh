#!/usr/bin/env bash
# Step 05: the INT8 micro-kernels side by side (D-46). Every opt_int8 kernel available in this
# build (ffn_bench --list-kernels), on GPT-2 small layer 6 and medium layer 12, M = 1..256, on 1
# thread and on all physical cores. On x86 this separates the steps of the kernel redesign:
#   x86          first kernel: 2x4 dot-product layout, |a|*sign(b,a), 256-bit
#   x86_avx2     4x16 broadcast layout (k-quad packed weights), same instructions as x86 on AVX2
#   x86_vnni256  4x32 broadcast, unsigned activations (no sign trick), 256-bit vpdpbusd
#   x86_vnni512  4x64 broadcast, unsigned activations, 512-bit vpdpbusd
# The stage times give GEMM-only throughput (gemm2 has no GELU; gemm1 includes the fused epilogue).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/05_int8_kernels "$0"

PC=$(pcores "$BUILD")
THREADS=${THREADS:-1,$PC}
KERNELS=$("$BUILD"/ffn_bench --list-kernels)
echo "kernels: $KERNELS" > "$STEP_DIR/kernels.txt"
for ml in gpt2:6 gpt2-medium:12; do
  model=${ml%%:*}; layer=${ml##*:}
  for k in $KERNELS; do
    record "${model}_$k" "$BUILD"/ffn_bench --weights=data/$model/layer$layer.ffnw --variants=opt_int8 --kernel=$k \
      --tokens=1,8,32,64,128,256 --threads=$THREADS --reps=20 --warmup=3 --stages --label="$(hostname -s)" \
      --csv="$STEP_DIR/kernels.csv"
  done
done
