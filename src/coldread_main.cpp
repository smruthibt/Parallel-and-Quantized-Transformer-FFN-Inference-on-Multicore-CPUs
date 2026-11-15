// ffn_coldread: why does a cold single-token FFN reach only ~28% of the DRAM roof? (D-63)
//
// Reads a read-only working set of S bytes, split into one private buffer per thread (first-touched by its
// owner, so pages are local), ONCE per timed repetition, after the caches were evicted -- the memory access
// pattern of one M = 1 call without any of the FFN arithmetic. Timed per repetition, median reported:
//   cold_read     write-touch flush (as ffn_bench --flush), then one read pass            (the reference)
//   cold_rdflush  flush by READING a big buffer (no dirty lines to write back)            (candidate: write-back)
//   cold_empty    write-touch flush, then an empty parallel region                        (fork/join after a flush)
//   warm_read     no flush, one read pass over data that is already cached                (cache-resident control)
// Sweeping S shows whether the cold time is a fixed cost plus S / bandwidth (least-squares fit printed for
// cold_read and cold_rdflush), which separates start-up cost from the bandwidth a transfer of this size reaches.
//
//   ./build/ffn_coldread --threads=16 [--sizes-mb=1,2,4,8.4,16,32,64] [--reps=300] [--flush-mb=256]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common.h"
#include "sysinfo.h"

using namespace ffn;

namespace {

volatile uint64_t g_sink;

uint64_t sum_buf(const uint64_t* __restrict p, size_t n) {
  uint64_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i + 8 <= n; i += 8)
    for (int j = 0; j < 8; ++j) s[j] += p[i + j];
  return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

std::vector<double> parse_list(const std::string& s) {
  std::vector<double> v;
  size_t p = 0;
  while (p < s.size()) {
    const size_t q = s.find(',', p);
    v.push_back(std::atof(s.substr(p, q - p).c_str()));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

enum Mode { ColdRead, ColdRdFlush, ColdEmpty, WarmRead };
const char* kName[] = {"cold_read", "cold_rdflush", "cold_empty", "warm_read"};

}  // namespace

int main(int argc, char** argv) {
  std::vector<double> threads = {static_cast<double>(physical_cores())};
  std::vector<double> sizes = {1, 2, 4, 8.4, 16, 32, 64};
  int reps = 300;
  long flush_mb = 256;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--threads=", 0) == 0) threads = parse_list(a.substr(10));
    else if (a.rfind("--sizes-mb=", 0) == 0) sizes = parse_list(a.substr(11));
    else if (a.rfind("--reps=", 0) == 0) reps = std::atoi(a.c_str() + 7);
    else if (a.rfind("--flush-mb=", 0) == 0) flush_mb = std::atol(a.c_str() + 11);
    else {
      std::fprintf(stderr, "usage: %s [--threads=16] [--sizes-mb=1,2,4,8.4,16,32,64] [--reps=300] [--flush-mb=256]\n", argv[0]);
      return 2;
    }
  }
  std::printf("# ffn_coldread\n");
  print_system_info(stdout);
  std::printf("# reps %d, flush %ld MB, median of reps\n\n", reps, flush_mb);

  const long fl_n = flush_mb << 20;
  const int nproc = std::max(1, physical_cores());
  uint8_t* fl = nullptr;
  if (posix_memalign(reinterpret_cast<void**>(&fl), 4096, static_cast<size_t>(fl_n)) != 0) return 1;
#pragma omp parallel for schedule(static) num_threads(nproc)
  for (long i = 0; i < fl_n; i += 64) fl[i] = 1;  // first touch spread over the cores
  std::memset(fl, 1, static_cast<size_t>(fl_n));

  std::printf("%7s %9s %-13s %11s %9s\n", "threads", "size_MB", "mode", "median_ms", "GB/s");
  for (double tdbl : threads) {
    const int T = static_cast<int>(tdbl);
    set_threads(T);
    std::vector<double> fit_x[2], fit_y[2];  // size in bytes, ms: cold_read and cold_rdflush
    for (double mb : sizes) {
      const size_t per = std::max<size_t>(static_cast<size_t>(mb * 1048576.0 / T), 4096) / 64 * 64;
      const size_t n = per / sizeof(uint64_t);
      std::vector<uint64_t*> buf(T, nullptr);
#pragma omp parallel num_threads(T)
      {
        void* p = nullptr;
        if (posix_memalign(&p, 4096, per) != 0) std::abort();
        std::memset(p, 1, per);  // first touch by the owning thread
        buf[thread_id()] = static_cast<uint64_t*>(p);
      }
      std::vector<uint64_t> sinks(T, 0);
      for (int mode = ColdRead; mode <= WarmRead; ++mode) {
        std::vector<double> ms;
        for (int rep = -3; rep < reps; ++rep) {  // 3 untimed warm-up repetitions
          if (mode == ColdRead || mode == ColdEmpty) {
#pragma omp parallel for schedule(static) num_threads(nproc)
            for (long i = 0; i < fl_n; i += 64) fl[i] = static_cast<uint8_t>(fl[i] + 1);
          } else if (mode == ColdRdFlush) {
            uint64_t acc = 0;
#pragma omp parallel for schedule(static) num_threads(nproc) reduction(+ : acc)
            for (long i = 0; i < fl_n; i += 64) acc += fl[i];
            g_sink = g_sink + acc;
          } else {  // warm: the previous read left the data in the caches; read once more untimed
#pragma omp parallel num_threads(T)
            sinks[thread_id()] += sum_buf(buf[thread_id()], n);
          }
          const double t0 = now_ms();
          if (mode == ColdEmpty) {
#pragma omp parallel num_threads(T)
            { __asm__ volatile("" ::: "memory"); }
          } else {
#pragma omp parallel num_threads(T)
            {
              __asm__ volatile("" ::: "memory");
              sinks[thread_id()] += sum_buf(buf[thread_id()], n);
            }
          }
          const double dt = now_ms() - t0;
          if (rep >= 0) ms.push_back(dt);
        }
        const double med = median(ms);
        const double bytes = static_cast<double>(per) * T;
        std::printf("%7d %9.2f %-13s %11.4f %9.1f\n", T, bytes / 1048576.0, kName[mode], med,
                    mode == ColdEmpty ? 0.0 : bytes / (med / 1000.0) / 1e9);
        std::fflush(stdout);
        if (mode == ColdRead || mode == ColdRdFlush) {
          fit_x[mode == ColdRead ? 0 : 1].push_back(bytes);
          fit_y[mode == ColdRead ? 0 : 1].push_back(med);
        }
      }
      for (uint64_t v : sinks) g_sink = g_sink + v;
      for (uint64_t* p : buf) std::free(p);
    }
    // least squares t = a + x * slope (x bytes, t ms): a = fixed cost, 1 / slope = asymptotic bandwidth
    for (int k = 0; k < 2; ++k) {
      const auto& x = fit_x[k];
      const auto& y = fit_y[k];
      const double m = static_cast<double>(x.size());
      if (m < 3) continue;
      double sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (size_t i = 0; i < x.size(); ++i) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
      }
      const double slope = (m * sxy - sx * sy) / (m * sxx - sx * sx);  // ms per byte
      const double a = (sy - slope * sx) / m;
      std::printf("# fit %-13s T=%d: fixed cost a = %.4f ms, asymptotic bandwidth = %.1f GB/s\n",
                  k == 0 ? "cold_read" : "cold_rdflush", T, a, slope > 0 ? 1.0 / slope / 1e6 : 0.0);
    }
  }
  std::free(fl);
  return 0;
}
