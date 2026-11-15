#include "numa_report.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace ffn {

#if defined(__linux__)

bool page_nodes(const void* p, size_t bytes, std::vector<int>* nodes) {
  nodes->clear();
  if (bytes == 0) return true;
  const uintptr_t pg = 4096;
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uintptr_t first = a & ~(pg - 1);
  const uintptr_t last = (a + bytes - 1) & ~(pg - 1);
  const size_t count = (last - first) / pg + 1;
  std::vector<void*> pages(count);
  for (size_t i = 0; i < count; ++i) pages[i] = reinterpret_cast<void*>(first + i * pg);
  nodes->assign(count, -1);
#ifdef SYS_move_pages
  // nodes == NULL: query only, status[i] = the node of page i (or -errno).
  const long r = syscall(SYS_move_pages, 0 /* this process */, static_cast<unsigned long>(count), pages.data(),
                         static_cast<const int*>(nullptr), nodes->data(), 0);
  return r == 0;
#else
  return false;
#endif
}

int cpu_node(int cpu) {
  if (cpu < 0) return -1;
  const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
  DIR* d = opendir(dir.c_str());
  if (!d) return -1;
  int node = -1;
  while (const dirent* e = readdir(d)) {
    if (std::string(e->d_name).rfind("node", 0) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') {
      node = std::atoi(e->d_name + 4);
      break;
    }
  }
  closedir(d);
  return node;
}

long vma_huge_kb(const void* p) {
  std::ifstream f("/proc/self/smaps");
  if (!f) return -1;
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  std::string line;
  bool inside = false;
  while (std::getline(f, line)) {
    unsigned long lo, hi;
    if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2) {  // "start-end perms offset dev inode": a new mapping
      inside = a >= lo && a < hi;
    } else if (inside && line.rfind("AnonHugePages:", 0) == 0) {
      return std::atol(line.c_str() + 14);
    }
  }
  return -1;
}

std::string read_small_file(const char* path) {
  std::ifstream f(path);
  std::string s;
  if (f) std::getline(f, s);
  return s;
}

#else  // not Linux: no page information

bool page_nodes(const void*, size_t, std::vector<int>* nodes) {
  nodes->clear();
  return false;
}
int cpu_node(int) { return -1; }
long vma_huge_kb(const void*) { return -1; }
std::string read_small_file(const char*) { return ""; }

#endif

void print_node_hist(std::FILE* out, const char* name, const void* p, size_t bytes) {
  std::vector<int> nodes;
  if (!page_nodes(p, bytes, &nodes)) {
    std::fprintf(out, "#   %-14s %zu B: page nodes unavailable\n", name, bytes);
    return;
  }
  std::map<int, size_t> h;
  size_t untouched = 0;
  for (int n : nodes) {
    if (n < 0) ++untouched;
    else ++h[n];
  }
  std::fprintf(out, "#   %-14s %9zu B, %5zu pages, nodes {", name, bytes, nodes.size());
  bool first = true;
  for (const auto& kv : h) {
    std::fprintf(out, "%s%d:%zu", first ? "" : ", ", kv.first, kv.second);
    first = false;
  }
  std::fprintf(out, "}, untouched %zu\n", untouched);
}

}  // namespace ffn
