# Helpers for recording experiments into results/<step>/ (sourced by scripts/steps/*.sh).
#
#   step_init results/NN_name "$0"   create the folder, copy the step script, snapshot the machine
#                                    (folder = results/NN_name$STEP_SUFFIX; ARC jobs set
#                                    STEP_SUFFIX=-<partition>, decisions.md D-36)
#   record NAME CMD [ARGS...]        run CMD, save stdout/stderr to logs/NAME.{stdout,stderr}.log,
#                                    append the exact command line and exit code to commands.txt
#
# summary.txt is written after the run (by hand or by scripts/summarize.py).

step_init() {
  STEP_DIR="$1${STEP_SUFFIX:-}"
  local script="$2"
  if [[ -e "$STEP_DIR" ]]; then
    local old="${STEP_DIR}.old-$(date +%Y%m%d-%H%M%S)"
    mv "$STEP_DIR" "$old"
    echo "note: previous $STEP_DIR moved to $old"
  fi
  mkdir -p "$STEP_DIR/logs"
  cp "$script" "$STEP_DIR/"
  : > "$STEP_DIR/commands.txt"
  {
    echo "date:      $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "host:      $(hostname)"
    echo "uname:     $(uname -a)"
    echo "load:      $(uptime)"
    if [[ "$(uname -s)" == Darwin ]]; then
      echo "cpu:       $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unavailable) ($(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo '?')P + $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo '?')E cores)"
      local memory_bytes
      memory_bytes=$(sysctl -n hw.memsize 2>/dev/null || true)
      if [[ $memory_bytes =~ ^[0-9]+$ ]]; then
        echo "memory:    $((memory_bytes / 1073741824)) GiB"
      else
        echo "memory:    unavailable (sysctl denied)"
      fi
    else
      echo "--- lscpu"
      lscpu 2>/dev/null || true
      echo "--- slurm"
      env | grep -E '^SLURM_(JOB_ID|JOB_NAME|JOB_PARTITION|JOB_NODELIST|CPUS_ON_NODE)=' 2>/dev/null || true
      echo "modules:   ${LOADEDMODULES:-}"
      echo "--- cache topology (level type size: CPUs sharing one instance)"
      for c in /sys/devices/system/cpu/cpu*/cache/index[0-9]*; do
        echo "L$(cat $c/level) $(cat $c/type) $(cat $c/size): $(cat $c/shared_cpu_list)"
      done 2>/dev/null | sort -u -V
    fi
    echo "--- environment"
    echo "BUILD=${BUILD:-build}"
    env | grep -E '^(OMP_|KMP_|OPENBLAS_|GOMP_)' | sort || true
    echo "--- compiler"
    ${CXX:-c++} --version 2>&1 | head -2
    echo "--- source hashes (sha256)"
    local srcs=(Makefile include/*.h src/*.cpp scripts/*.py scripts/*.sh scripts/steps/*.sh scripts/arc/*)
    shasum -a 256 "${srcs[@]}" 2>/dev/null || sha256sum "${srcs[@]}"
  } > "$STEP_DIR/env.txt" 2>&1
  echo "recording into $STEP_DIR"
}

record() {
  local name="$1"
  shift
  { printf '$'; printf ' %q' "$@"; printf '\n'; } >> "$STEP_DIR/commands.txt"
  local rc=0
  "$@" > "$STEP_DIR/logs/$name.stdout.log" 2> "$STEP_DIR/logs/$name.stderr.log" || rc=$?
  printf '  -> exit %d  [logs/%s.*.log]\n' "$rc" "$name" >> "$STEP_DIR/commands.txt"
  echo "  $name: exit $rc"
  return $rc
}

# pcores BUILD   physical core count as ffn_bench sees it (SMT siblings excluded; D-29)
pcores() {
  "$1"/ffn_bench --omp-overhead --threads=1 2>/dev/null | awk '/^# cores/{print $4; exit}'
}

# thread_list N  1,2,4,...,N (the ffn_bench default list, D-29)
thread_list() {
  local n=$1 t=1 out=""
  while (( t < n )); do out+="$t,"; t=$((t * 2)); done
  echo "${out}$n"
}
