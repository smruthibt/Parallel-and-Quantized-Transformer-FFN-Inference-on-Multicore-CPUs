// Page-level NUMA diagnostics (Linux only; stubs elsewhere). Used by `ffn_bench --page-report` to check where the
// weight pages really are, instead of inferring it from timings (D-62).
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace ffn {

// For every 4 KB page overlapping [p, p + bytes): the NUMA node that holds it, or a negative errno
// (-ENOENT: the page was never touched). Uses move_pages(2) in query mode (no page is moved). Returns false when
// the call is unavailable. nodes[0] belongs to the page that contains p.
bool page_nodes(const void* p, size_t bytes, std::vector<int>* nodes);

// NUMA node of a CPU from sysfs, -1 if unknown.
int cpu_node(int cpu);

// AnonHugePages (kB) of the mapping that contains p, from /proc/self/smaps; -1 if unknown.
long vma_huge_kb(const void* p);

// Value of a one-line /proc or /sys file ("" if unreadable), trimmed.
std::string read_small_file(const char* path);

// "name: bytes, pages, nodes {0:n0, 1:n1, ...}, untouched n" on one line.
void print_node_hist(std::FILE* out, const char* name, const void* p, size_t bytes);

}  // namespace ffn
