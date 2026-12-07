// ffn_bench: times every FFN variant over token counts and thread counts and
// reports latency statistics, throughput, per-stage times, memory and error.
// Run with --help for options. Results go to stdout (human-readable) and,
// with --csv, one row per (variant, M, threads) appended to a CSV file.
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

#include "ffn.h"
#include "numa_report.h"
#include "sysinfo.h"

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using namespace ffn;

namespace {

struct Options {
  std::string weights, acts, csv, label;
  int syn_d = 768, syn_f = 3072;
  std::vector<Variant> variants;
  std::vector<int> tokens = {1, 8, 32, 64, 128, 256};
  std::vector<int> threads;  // empty -> 1, 2, 4, ... up to the physical core count
  int reps = 30, warmup = 5;
  QuantConfig qc;
  Int8Kernel kernel = Int8Kernel::Auto;
  bool fuse = true;
  int flush_mb = 0;  // 0 = warm cache (no flush between repetitions)
  std::string flush_mode = "write";
  std::string flush_place = "main";
  bool omp_overhead = false;
  bool stages = false;
  bool page_report = false;  // --page-report: where the weight pages are (D-62)
  int cycle = 1;             // --cycle=L: L layers (independent weight copies) called in turn (D-71)
  int cycle_gap_mb = 0;      // --cycle-gap-mb=N: read a separate N MB buffer per layer between calls
  uint64_t seed = 42;
};

void usage() {
  std::printf(
      "usage: ffn_bench [options]\n"
      "  --weights=PATH        FFN weights (.ffnw from scripts/export_gpt2.py); omit for synthetic\n"
      "  --acts=PATH           captured activations (.ffna); default: weights path with .ffna\n"
      "  --synthetic=D,F       synthetic d_model,d_ff (default 768,3072)\n"
      "  --variants=LIST|all   serial_fp32,parallel_fp32,serial_int8,parallel_int8,opt_int8,openblas\n"
      "  --tokens=LIST         token counts M (default 1,8,32,64,128,256)\n"
      "  --threads=LIST        thread counts for parallel variants (default 1,2,4,..,physical cores)\n"
      "  --reps=N --warmup=N   timed / untimed repetitions per configuration (default 30 / 5)\n"
      "  --wq=per_tensor|per_channel     weight scale granularity (default per_channel)\n"
      "  --aq=sym|asym                   activation scheme (default sym)\n"
      "  --agran=per_tensor|per_token    activation scale granularity (default per_tensor)\n"
      "  --kernel=auto|scalar|neon_dot|neon_i8mm|x86|x86_avx2|x86_vnni256|x86_vnni512\n"
      "                        opt_int8 micro-kernel (default auto = best available; see --list-kernels)\n"
      "  --no-fuse             opt_int8: separate dequant/bias/GELU pass instead of fused epilogue\n"
      "  --decomp=auto|rows|tiles  parallel decomposition of the GEMMs (default auto)\n"
      "  --tile=T              midterm_fp32 tile edge (default 64; midterm-tuned: 256 Rome, 48 Turin)\n"
      "  --place=main|block    first touch of the packed INT8 weights: calling thread (default) or one column\n"
      "                        block per thread (NUMA placement, D-60; uses the largest --threads value)\n"
      "  --flush=MB            evict caches before every timed repetition by touching MB megabytes\n"
      "  --flush-mode=write|read  write-touch (default) or read-only eviction; read avoids repeated dirtying\n"
      "  --flush-place=main|mapped|local  eviction allocation: original malloc (default), or 4 KB mapping\n"
      "                        with inherited policy/serial touch (mapped), or local touch per worker (local)\n"
      "                        (mapped/local: Linux; local overrides numactl policy for this buffer alone)\n"
      "  --cycle=L             time L layers called in turn, as in a model's decode step: L independent copies\n"
      "                        of the weights, every call timed, so each layer is evicted by the others (D-71)\n"
      "  --cycle-gap-mb=N      with --cycle: between two layers, read a separate N MB buffer per layer (all\n"
      "                        threads, untimed), standing in for the layer's attention weights\n"
      "  --par-threshold=N     element-wise stages fork threads only above N elements (default 8192)\n"
      "  --seed=N              seed for synthetic data (default 42)\n"
      "  --csv=PATH            append one row per configuration to PATH\n"
      "  --label=STR           free-form label stored in the CSV (e.g. machine name)\n"
      "  --stages              also print per-stage median times\n"
      "  --page-report         print the NUMA node of every weight page vs the node of the thread that reads it\n"
      "                        (opt_int8; after packing and after timing; Linux)\n"
      "  --omp-overhead        measure OpenMP fork/join and barrier cost per thread count, then exit\n"
      "  --list-kernels        print the opt_int8 kernels available in this build, one per line, then exit\n");
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep))
    if (!item.empty()) out.push_back(item);
  return out;
}

bool parse_ints(const std::string& s, std::vector<int>* out) {
  out->clear();
  for (const std::string& t : split(s, ',')) {
    char* end = nullptr;
    const long v = std::strtol(t.c_str(), &end, 10);
    if (*end != '\0' || v <= 0) return false;
    out->push_back(static_cast<int>(v));
  }
  return !out->empty();
}

bool parse_args(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const size_t eq = a.find('=');
    const std::string key = a.substr(0, eq);
    const std::string val = eq == std::string::npos ? "" : a.substr(eq + 1);
    std::vector<int> ints;
    bool ok = true;
    if (key == "--help" || key == "-h") {
      usage();
      std::exit(0);
    } else if (key == "--weights") o->weights = val;
    else if (key == "--acts") o->acts = val;
    else if (key == "--synthetic") {
      ok = parse_ints(val, &ints) && ints.size() == 2;
      if (ok) o->syn_d = ints[0], o->syn_f = ints[1];
    } else if (key == "--variants") {
      o->variants.clear();
      if (val == "all") {
        for (Variant v : kAllVariants) o->variants.push_back(v);
      } else {
        for (const std::string& s : split(val, ',')) {
          Variant v;
          if (!parse_variant(s, &v)) {
            std::fprintf(stderr, "unknown variant '%s'\n", s.c_str());
            return false;
          }
          o->variants.push_back(v);
        }
      }
    } else if (key == "--tokens") ok = parse_ints(val, &o->tokens);
    else if (key == "--threads") ok = parse_ints(val, &o->threads);
    else if (key == "--reps") ok = parse_ints(val, &ints) && (o->reps = ints[0], true);
    else if (key == "--warmup") o->warmup = std::atoi(val.c_str());
    else if (key == "--wq") ok = parse_wgran(val, &o->qc.wgran);
    else if (key == "--aq") {
      ok = val == "sym" || val == "asym";
      o->qc.asym = val == "asym";
    } else if (key == "--agran") ok = parse_agran(val, &o->qc.agran);
    else if (key == "--kernel") ok = parse_kernel(val, &o->kernel);
    else if (key == "--no-fuse") o->fuse = false;
    else if (key == "--decomp") ok = parse_decomp(val, &g_decomp);
    else if (key == "--place") ok = parse_place(val, &g_weight_place);
    else if (key == "--tile") ok = parse_ints(val, &ints) && (g_midterm_tile = ints[0], true);
    else if (key == "--flush") o->flush_mb = val.empty() ? 256 : std::atoi(val.c_str());
    else if (key == "--flush-mode") {
      ok = val == "write" || val == "read";
      if (ok) o->flush_mode = val;
    }
    else if (key == "--flush-place") {
      ok = val == "main";
#if defined(__linux__) && defined(SYS_mbind)
      ok = ok || val == "local" || val == "mapped";
#endif
      if (ok) o->flush_place = val;
    }
    else if (key == "--cycle") ok = (o->cycle = std::atoi(val.c_str())) >= 1;
    else if (key == "--cycle-gap-mb") ok = (o->cycle_gap_mb = std::atoi(val.c_str())) >= 0;
    else if (key == "--par-threshold") g_par_threshold = std::atol(val.c_str());
    else if (key == "--seed") o->seed = std::strtoull(val.c_str(), nullptr, 10);
    else if (key == "--csv") o->csv = val;
    else if (key == "--label") o->label = val;
    else if (key == "--stages") o->stages = true;
    else if (key == "--page-report") o->page_report = true;
    else if (key == "--omp-overhead") o->omp_overhead = true;
    else if (key == "--list-kernels") {
      for (Int8Kernel k : {Int8Kernel::Scalar, Int8Kernel::NeonDot, Int8Kernel::NeonI8mm, Int8Kernel::X86,
                           Int8Kernel::X86Avx2, Int8Kernel::X86Vnni256, Int8Kernel::X86Vnni512})
        if (kernel_available(k)) std::printf("%s\n", kernel_name(k));
      std::exit(0);
    }
    else {
      std::fprintf(stderr, "unknown option '%s' (see --help)\n", a.c_str());
      return false;
    }
    if (!ok) {
      std::fprintf(stderr, "bad value in '%s'\n", a.c_str());
      return false;
    }
  }
  if (o->variants.empty())
    for (Variant v : kAllVariants)
      if (variant_available(v)) o->variants.push_back(v);
  if (o->threads.empty()) {
    const int pc = physical_cores();
    for (int t = 1; t < pc; t *= 2) o->threads.push_back(t);
    o->threads.push_back(pc);
  }
  if (o->cycle > 1 && o->flush_mb > 0) {
    std::fprintf(stderr, "--cycle and --flush are alternative ways to evict the weights; use one\n");
    return false;
  }
  if (o->cycle_gap_mb > 0 && o->cycle < 2) {
    std::fprintf(stderr, "--cycle-gap-mb needs --cycle=L with L >= 2\n");
    return false;
  }
  if (!kernel_available(o->kernel)) {
    std::fprintf(stderr, "kernel '%s' is not available in this build\n", kernel_name(o->kernel));
    return false;
  }
  return true;
}

struct Stats {
  double median = 0, p10 = 0, p90 = 0, mean = 0, stdev = 0, min = 0;
};

double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  const double pos = p * (sorted.size() - 1);
  const size_t lo = static_cast<size_t>(pos);
  const size_t hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

Stats stats_of(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.median = percentile(v, 0.5);
  s.p10 = percentile(v, 0.1);
  s.p90 = percentile(v, 0.9);
  s.min = v.front();
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / v.size();
  double var = 0;
  for (double x : v) var += (x - s.mean) * (x - s.mean);
  s.stdev = v.size() > 1 ? std::sqrt(var / (v.size() - 1)) : 0;
  return s;
}

// Keep the original allocation for historical comparisons. The diagnostic local
// mapping overrides process-wide interleave only for the eviction buffer.
struct FlushBuffer {
  Buffer<uint8_t> main;
  uint8_t* mapped = nullptr;
  size_t mapped_bytes = 0;
  ~FlushBuffer() {
#if defined(__linux__)
    if (mapped) munmap(mapped, mapped_bytes);
#endif
  }
  uint8_t* prepare(size_t bytes, const std::string& place) {
    if (place == "main") {
      if (main.size() < bytes) main.resize(bytes);
      return main.data();
    }
#if defined(__linux__) && defined(SYS_mbind)
    if (mapped_bytes < bytes) {
      if (mapped) munmap(mapped, mapped_bytes);
      void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) { std::perror("mmap flush buffer"); std::exit(1); }
      mapped = static_cast<uint8_t*>(p);
      mapped_bytes = bytes;
      // Fresh anonymous pages: no migration and no elevated capabilities needed.
      if (place == "local" &&
          syscall(SYS_mbind, mapped, bytes, MPOL_LOCAL, static_cast<const unsigned long*>(nullptr), 0UL, 0U) != 0) {
        std::perror("mbind flush buffer (local)"); std::exit(1);
      }
      if (madvise(mapped, bytes, MADV_NOHUGEPAGE) != 0) {
        std::perror("madvise flush buffer (NOHUGEPAGE)"); std::exit(1);
      }
      const long n = static_cast<long>(bytes);
#ifdef _OPENMP
      const int nt = omp_get_num_procs();
#endif
#pragma omp parallel for schedule(static) num_threads(nt) if (place == "local")
      for (long i = 0; i < n; i += 64) mapped[i] = 0;
    }
    return mapped;
#else
    std::fprintf(stderr, "mapped/local flush placement is unavailable\n");
    std::exit(1);
#endif
  }
} flush_buffer;

// Touch a buffer larger than the last-level cache on all cores so the next
// repetition starts with cold caches (weights must come from DRAM).
void flush_caches(size_t bytes, bool read_only, const std::string& place) {
  uint8_t* p = flush_buffer.prepare(bytes, place);
  const long n = static_cast<long>(bytes);
#ifdef _OPENMP
  const int nt = omp_get_num_procs();
#endif
  if (read_only) {
    uint64_t sum = 0;
#pragma omp parallel for schedule(static) num_threads(nt) reduction(+ : sum)
    for (long i = 0; i < n; i += 64) sum += p[i];
    static volatile uint64_t sink;
    sink = sum;
    (void)sink;
  } else {
#pragma omp parallel for schedule(static) num_threads(nt)
    for (long i = 0; i < n; i += 64) p[i] = static_cast<uint8_t>(p[i] + 1);
  }
}

void omp_overhead_bench(const std::vector<int>& threads) {
#ifdef _OPENMP
  std::printf("%8s %16s %14s\n", "threads", "fork_join_us", "barrier_us");
  for (int t : threads) {
    set_threads(t);
    const int iters = 5000;
    for (int w = 0; w < 100; ++w) {
#pragma omp parallel
      { asm volatile("" ::: "memory"); }
    }
    double t0 = now_ms();
    for (int it = 0; it < iters; ++it) {
#pragma omp parallel
      { asm volatile("" ::: "memory"); }
    }
    const double fork_us = (now_ms() - t0) * 1000.0 / iters;
    t0 = now_ms();
#pragma omp parallel
    {
      for (int it = 0; it < iters; ++it) {
#pragma omp barrier
      }
    }
    const double bar_us = (now_ms() - t0) * 1000.0 / iters;
    std::printf("%8d %16.3f %14.3f\n", t, fork_us, bar_us);
  }
#else
  (void)threads;
  std::printf("built without OpenMP\n");
#endif
}

const char* kCsvHeader =
    "label,weights,d_model,d_ff,variant,kernel,decomp,fused,wq,aq,agran,M,threads,omp_schedule,reps,warmup,flush_mb,"
    "median_ms,p10_ms,p90_ms,mean_ms,std_ms,min_ms,tokens_per_s,gops,speedup_vs_serial_fp32,"
    "rel_l2_vs_fp32,max_abs_vs_fp32,rel_l2_vs_torch,max_abs_vs_torch,"
    "t_quant_x,t_gemm1,t_bias_gelu,t_quant_h,t_gemm2,t_bias2,prep_ms,weight_bytes,meta_bytes,workspace_bytes,"
    "peak_rss_bytes,tile,flush_mode,flush_place,cycle_layers,cycle_gap_mb";

void copy_weights(const FFNWeights& src, FFNWeights* dst) {
  dst->d_model = src.d_model;
  dst->d_ff = src.d_ff;
  const std::pair<const Buffer<float>*, Buffer<float>*> parts[] = {
      {&src.W1, &dst->W1}, {&src.b1, &dst->b1}, {&src.W2, &dst->W2}, {&src.b2, &dst->b2}};
  for (const auto& pr : parts) {
    pr.second->resize_uninit(pr.first->size());
    std::memcpy(pr.second->data(), pr.first->data(), pr.first->bytes());
  }
}

// Reads every cache line of buf with all threads (untimed traffic between two layers in --cycle mode).
volatile uint64_t g_gap_sink = 0;
void read_gap(const Buffer<uint64_t>& buf) {
  const long lines = static_cast<long>(buf.size() / 8);
  const uint64_t* p = buf.data();
  uint64_t s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static)
  for (long i = 0; i < lines; ++i) s += p[i * 8];
  g_gap_sink = g_gap_sink + s;
}

bool file_is_empty(const std::string& path) {
  std::ifstream f(path, std::ios::ate | std::ios::binary);
  return !f.good() || f.tellg() == 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse_args(argc, argv, &o)) return 2;
  normalize_omp_schedule();

  std::printf("# ffn_bench");
  for (int i = 1; i < argc; ++i) std::printf(" %s", argv[i]);
  std::printf("\n");
  print_system_info(stdout);

  if (o.omp_overhead) {
    omp_overhead_bench(o.threads);
    return 0;
  }

  // ---- data
  FFNWeights w;
  std::string err;
  if (!o.weights.empty()) {
    if (!load_ffn_weights(o.weights, &w, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    if (o.acts.empty() && o.weights.size() > 5 && o.weights.substr(o.weights.size() - 5) == ".ffnw")
      o.acts = o.weights.substr(0, o.weights.size() - 5) + ".ffna";
  } else {
    synthetic_weights(o.syn_d, o.syn_f, o.seed, &w);
  }
  const int d = w.d_model, f = w.d_ff;
  const int want_max = *std::max_element(o.tokens.begin(), o.tokens.end());

  Buffer<float> X, Ytorch;
  int n_avail = want_max;
  if (!o.acts.empty()) {
    int ad = 0;
    if (!load_ffn_acts(o.acts, &X, &Ytorch, &n_avail, &ad, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    if (ad != d) {
      std::fprintf(stderr, "error: activations have width %d but d_model is %d\n", ad, d);
      return 1;
    }
  } else {
    synthetic_acts(want_max, d, o.seed + 1, &X);
  }
  std::vector<int> tokens;
  for (int m : o.tokens) {
    if (m <= n_avail) tokens.push_back(m);
    else std::fprintf(stderr, "warning: skipping M=%d (only %d captured tokens)\n", m, n_avail);
  }
  if (tokens.empty()) return 1;
  const int max_m = *std::max_element(tokens.begin(), tokens.end());

  std::printf("# data           : %s (d_model=%d d_ff=%d), activations: %s (%d tokens)\n",
              o.weights.empty() ? "synthetic" : o.weights.c_str(), d, f, o.acts.empty() ? "synthetic" : o.acts.c_str(),
              n_avail);
  std::printf(
      "# config         : %s kernel=%s fuse=%d decomp=%s place=%s midterm_tile=%d reps=%d warmup=%d flush=%dMB "
      "flush_mode=%s flush_place=%s par_threshold=%ld cycle=%d cycle_gap_mb=%d\n",
      o.qc.describe().c_str(), kernel_name(resolve_kernel(o.kernel)), o.fuse, decomp_name(g_decomp), place_name(g_weight_place), g_midterm_tile,
      o.reps, o.warmup, o.flush_mb, o.flush_mode.c_str(), o.flush_place.c_str(), g_par_threshold, o.cycle,
      o.cycle_gap_mb);

  // ---- --cycle: independent copies of the weights (FP32 runners read them; INT8 runners pack their own
  // copy from the original) and one gap buffer per layer.
  std::vector<FFNWeights> copies(static_cast<size_t>(o.cycle - 1));
  for (FFNWeights& c : copies) copy_weights(w, &c);
  std::vector<Buffer<uint64_t>> gaps(o.cycle_gap_mb > 0 ? static_cast<size_t>(o.cycle) : 0);
  for (size_t l = 0; l < gaps.size(); ++l) {
    gaps[l].resize_uninit((static_cast<size_t>(o.cycle_gap_mb) << 20) / sizeof(uint64_t));
    for (size_t i = 0; i < gaps[l].size(); ++i) gaps[l][i] = i + l;
  }

  // ---- FP32 reference output (the FFN is row-independent, so the first M
  // rows of a max_m-row run are the reference for every M).
  Buffer<float> Yref(static_cast<size_t>(max_m) * d);
  {
    FFNRunner ref(w, Variant::SerialFP32, o.qc, Int8Kernel::Auto, max_m);
    ref.run(X.data(), max_m, Yref.data());
  }

  std::FILE* csv = nullptr;
  if (!o.csv.empty()) {
    const bool header = file_is_empty(o.csv);
    if (!header) {
      std::ifstream existing(o.csv);
      std::string columns;
      std::getline(existing, columns);
      if (columns != kCsvHeader) {
        std::fprintf(stderr, "error: CSV schema differs in %s; use a new output file\n", o.csv.c_str());
        return 1;
      }
    }
    csv = std::fopen(o.csv.c_str(), "a");
    if (!csv) {
      std::fprintf(stderr, "error: cannot open %s\n", o.csv.c_str());
      return 1;
    }
    if (header) std::fprintf(csv, "%s\n", kCsvHeader);
  }

  std::printf("\n%-14s %-9s %5s %4s %10s %9s %9s %6s %10s %8s %8s %11s %11s\n", "variant", "kernel", "M", "thr",
              "median_ms", "p10", "p90", "cv%", "tok/s", "GOP/s", "x_sfp32", "relL2_fp32", "relL2_torch");

  std::map<int, double> serial_fp32_median;
  Buffer<float> Y(static_cast<size_t>(max_m) * d);
  const double ops_per_token = 4.0 * d * f;  // two GEMMs, 2 ops per multiply-add

  for (Variant v : o.variants) {
    if (!variant_available(v)) {
      std::fprintf(stderr, "warning: %s not available in this build, skipped\n", variant_name(v));
      continue;
    }
    // --place=block cuts the weights by the thread count in force when they are packed.
    if (g_weight_place != WeightPlace::Main && v == Variant::OptINT8)
      set_threads(*std::max_element(o.threads.begin(), o.threads.end()));
    std::vector<std::unique_ptr<FFNRunner>> layers;
    for (int l = 0; l < o.cycle; ++l) {
      const FFNWeights& lw = (l == 0 || variant_is_int8(v)) ? w : copies[static_cast<size_t>(l - 1)];
      layers.push_back(std::make_unique<FFNRunner>(lw, v, o.qc, o.kernel, max_m, o.fuse));
    }
    FFNRunner& runner = *layers[0];
    const char* kname = v == Variant::OptINT8 ? kernel_name(runner.kernel()) : v == Variant::MidtermFP32 ? "4x16" : "-";
    // midterm_fp32 has its own tiling (tile^3 blocks over 2-D C tiles), not --decomp.
    const char* dname = v == Variant::MidtermFP32 ? "midterm" : decomp_name(g_decomp);
    const std::vector<int> thr = variant_is_parallel(v) ? o.threads : std::vector<int>{1};
    const int page_threads = *std::max_element(o.threads.begin(), o.threads.end());
    if (o.page_report && v == Variant::OptINT8) runner.report_placement(stdout, page_threads, "after packing");

    for (int M : tokens) {
      for (int t : thr) {
        set_threads(t);
        if (v == Variant::OpenBLAS) set_blas_threads(t);
        // Initialize and exercise the flush before timing. In read mode this also
        // keeps initial first-touch writes out of the first measured repetition.
        if (o.flush_mb > 0 && o.flush_mode == "read")
          for (int i = 0; i < 3; ++i)
            flush_caches(static_cast<size_t>(o.flush_mb) << 20, o.flush_mode == "read", o.flush_place);
        // One repetition = one call per layer, in order (one call when --cycle is not given); every call is
        // a sample, and a --cycle-gap-mb read precedes each call outside the timed region.
        for (int i = 0; i < o.warmup; ++i)
          for (int l = 0; l < o.cycle; ++l) {
            if (!gaps.empty()) read_gap(gaps[static_cast<size_t>(l)]);
            layers[static_cast<size_t>(l)]->run(X.data(), M, Y.data());
          }

        std::vector<double> total;
        std::vector<std::vector<double>> st(kNumStages);
        double stage[kNumStages];
        for (int r = 0; r < o.reps; ++r) {
          for (int l = 0; l < o.cycle; ++l) {
            if (o.flush_mb > 0)
              flush_caches(static_cast<size_t>(o.flush_mb) << 20, o.flush_mode == "read", o.flush_place);
            if (!gaps.empty()) read_gap(gaps[static_cast<size_t>(l)]);
            const double t0 = now_ms();
            layers[static_cast<size_t>(l)]->run(X.data(), M, Y.data(), stage);
            total.push_back(now_ms() - t0);
            for (int s = 0; s < kNumStages; ++s) st[s].push_back(stage[s]);
          }
        }
        const Stats S = stats_of(total);
        double stage_med[kNumStages];
        for (int s = 0; s < kNumStages; ++s) stage_med[s] = stats_of(st[s]).median;

        const size_t n = static_cast<size_t>(M) * d;
        const double e_fp32 = rel_l2(Y.data(), Yref.data(), n);
        const double m_fp32 = max_abs_err(Y.data(), Yref.data(), n);
        const bool have_torch = !Ytorch.empty();
        const double e_torch = have_torch ? rel_l2(Y.data(), Ytorch.data(), n) : NAN;
        const double m_torch = have_torch ? max_abs_err(Y.data(), Ytorch.data(), n) : NAN;
        if (v == Variant::SerialFP32) serial_fp32_median[M] = S.median;
        const double speedup =
            serial_fp32_median.count(M) ? serial_fp32_median[M] / S.median : NAN;
        const double tok_s = M / (S.median / 1000.0);
        const double gops = ops_per_token * M / (S.median / 1000.0) / 1e9;
        const MemoryReport mem = runner.memory(M);

        std::printf("%-14s %-9s %5d %4d %10.4f %9.4f %9.4f %6.1f %10.0f %8.1f %8.2f %11.3e %11.3e\n",
                    variant_name(v), kname, M, t, S.median, S.p10, S.p90, 100.0 * S.stdev / S.mean, tok_s, gops,
                    speedup, e_fp32, e_torch);
        if (o.stages) {
          std::printf("%22s stages(ms):", "");
          for (int s = 0; s < kNumStages; ++s)
            if (stage_med[s] > 0) std::printf(" %s=%.4f", kStageNames[s], stage_med[s]);
          std::printf("\n");
        }
        std::fflush(stdout);

        if (csv) {
          std::fprintf(csv, "%s,%s,%d,%d,%s,%s,%s,%d,%s,%s,%s,%d,%d,%s,%d,%d,%d,", o.label.c_str(),
                       o.weights.empty() ? "synthetic" : o.weights.c_str(), d, f, variant_name(v), kname,
                       dname, v == Variant::OptINT8 ? static_cast<int>(o.fuse) : 0,
                       o.qc.wgran == WeightGran::PerTensor ? "per_tensor" : "per_channel",
                       o.qc.asym ? "asym" : "sym", o.qc.agran == ActGran::PerTensor ? "per_tensor" : "per_token", M, t,
                       omp_schedule_string().c_str(), o.reps, o.warmup, o.flush_mb);
          std::fprintf(csv, "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.4f,%.4f,", S.median, S.p10, S.p90, S.mean,
                       S.stdev, S.min, tok_s, gops, speedup);
          std::fprintf(csv, "%.6e,%.6e,%.6e,%.6e,", e_fp32, m_fp32, e_torch, m_torch);
          for (int s = 0; s < kNumStages; ++s) std::fprintf(csv, "%.6f,", stage_med[s]);
          std::fprintf(csv, "%.3f,%zu,%zu,%zu,%zu,%d,%s,%s,%d,%d\n", runner.prep_ms(), mem.weight_bytes, mem.meta_bytes,
                       mem.workspace_bytes, peak_rss_bytes(), v == Variant::MidtermFP32 ? g_midterm_tile : 0,
                       o.flush_mb > 0 ? o.flush_mode.c_str() : "none",
                       o.flush_mb > 0 ? o.flush_place.c_str() : "none", o.cycle, o.cycle_gap_mb);
          std::fflush(csv);
        }
      }
    }
    if (o.page_report && v == Variant::OptINT8) runner.report_placement(stdout, page_threads, "after timing");
  }
  if (csv) std::fclose(csv);
  if (o.page_report && o.flush_mb > 0) {
    const void* p = o.flush_place == "main" ? flush_buffer.main.data() : flush_buffer.mapped;
    print_node_hist(stdout, "flush buffer", p, static_cast<size_t>(o.flush_mb) << 20);
    std::printf("# flush mapping huge pages: %ld kB\n", vma_huge_kb(p));
  }
  std::printf("\n# peak RSS (whole process): %.1f MiB\n", peak_rss_bytes() / 1048576.0);
  return 0;
}
