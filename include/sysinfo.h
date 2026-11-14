// Hardware / build / runtime information recorded with every experiment.
#pragma once

#include <cstdio>
#include <string>

namespace ffn {

std::string cpu_model();
int physical_cores();  // falls back to logical CPUs if unknown
size_t peak_rss_bytes();
std::string omp_schedule_string();
// Pins the OpenMP runtime schedule to static unless OMP_SCHEDULE is set.
// (libomp defaults to static but GCC's libgomp defaults to dynamic,1, which
// would make Mac and Linux runs incomparable.)
void normalize_omp_schedule();
void print_system_info(std::FILE* out);

}  // namespace ffn
