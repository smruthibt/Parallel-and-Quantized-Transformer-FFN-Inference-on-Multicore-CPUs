// ffn_membw: read bandwidth vs working-set size, the memory ceilings of the roofline (D-49).
//
// FFN weights are a read-only stream, so this measures reads only (STREAM triad, which also
// writes, is run separately). Each of T threads repeatedly sums its own private buffer of S/T
// bytes (first-touched by that thread, so pages are local to its NUMA node); the aggregate
// working set S sweeps from L1-sized to far beyond the last-level cache. Reported: aggregate GB/s
// (bytes read / time) and GB/s per thread.
//
//   ./build/ffn_membw --threads=1,16 [--max-mb=1024]
#include <cstdio>
#include <string>
#include <vector>

#include "common.h"
#include "sysinfo.h"

using namespace ffn;

namespace {

volatile uint64_t g_sink;

// Sum of n uint64 with 8 independent accumulators (vectorised by the compiler).
uint64_t sum_buf(const uint64_t* __restrict p, size_t n) {
  uint64_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i + 8 <= n; i += 8)
    for (int j = 0; j < 8; ++j) s[j] += p[i + j];
  return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  size_t p = 0;
  while (p < s.size()) {
    const size_t q = s.find(',', p);
    v.push_back(std::atoi(s.substr(p, q - p).c_str()));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> threads = {1, physical_cores()};
  long max_mb = 1024;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--threads=", 0) == 0) threads = parse_list(a.substr(10));
    else if (a.rfind("--max-mb=", 0) == 0) max_mb = std::atol(a.c_str() + 9);
    else {
      std::fprintf(stderr, "usage: %s [--threads=1,16] [--max-mb=1024]\n", argv[0]);
      return 2;
    }
  }
  std::printf("# ffn_membw\n");
  print_system_info(stdout);
  std::printf("\n%7s %14s %12s %12s %8s\n", "threads", "working_set_KB", "GB/s", "GB/s/thread", "passes");
  const size_t max_bytes = static_cast<size_t>(max_mb) << 20;
  for (int T : threads) {
    set_threads(T);
    std::vector<uint64_t*> buf(T, nullptr);
    const size_t per_max = round_up(max_bytes / T, 4096);
#pragma omp parallel num_threads(T)
    {
#ifdef _OPENMP
      const int id = omp_get_thread_num();
#else
      const int id = 0;
#endif
      void* p = nullptr;
      if (posix_memalign(&p, 4096, per_max) != 0) std::abort();
      std::memset(p, 1, per_max);  // first touch by the owning thread
      buf[id] = static_cast<uint64_t*>(p);
    }
    std::vector<uint64_t> sinks(T, 0);
    for (size_t S = 16 << 10; S <= max_bytes; S *= 2) {
      const size_t per = std::max<size_t>(S / T, 512) / 64 * 64;  // bytes per thread
      const size_t n = per / sizeof(uint64_t);
      // calibrate: passes so that one measurement takes >= ~40 ms
      double t1 = now_ms();
      g_sink = g_sink + sum_buf(buf[0], n);
      t1 = std::max(now_ms() - t1, 1e-4);
      const long passes = std::max(3L, static_cast<long>(40.0 / t1));
      double best = 1e30;
      for (int rep = 0; rep < 3; ++rep) {
        double t0 = 0;
#pragma omp parallel num_threads(T)
        {
#ifdef _OPENMP
          const int id = omp_get_thread_num();
#else
          const int id = 0;
#endif
          uint64_t s = 0;
          s += sum_buf(buf[id], n);  // warm this thread's share
#pragma omp barrier
#pragma omp master
          t0 = now_ms();
#pragma omp barrier
          for (long r = 0; r < passes; ++r) {
            // Memory clobber: the compiler must assume the buffer changed, so it cannot compute the
            // (pure, loop-invariant) sum once and reuse it -- GCC did that on rome (D-49).
            __asm__ volatile("" ::: "memory");
            s += sum_buf(buf[id], n);
          }
#pragma omp barrier
#pragma omp master
          best = std::min(best, now_ms() - t0);
          sinks[id] += s;
        }
      }
      const double gbs = static_cast<double>(per) * T * passes / (best / 1000.0) / 1e9;
      std::printf("%7d %14zu %12.1f %12.1f %8ld\n", T, S / 1024, gbs, gbs / T, passes);  // nominal S
      std::fflush(stdout);
    }
    for (uint64_t v : sinks) g_sink = g_sink + v;
    for (uint64_t* p : buf) std::free(p);
  }
  return 0;
}
