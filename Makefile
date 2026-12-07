# Parallel and Quantized Transformer FFN Inference -- build
#
#   make                 build build/ffn_bench, ffn_test, ffn_accuracy, ffn_peak, ffn_membw
#                        (+ build/stream, the course STREAM from midterm_ref/tools, OpenMP builds)
#   make test            build and run the unit tests
#   make lib             build/libffn.so (.dylib on macOS): the FFN behind a C interface (include/ffn_capi.h),
#                        for Python (scripts/native_ffn.py). LIB_OMP_LIBS=... links it against another OpenMP
#                        runtime, e.g. the one PyTorch bundles, so a process uses only one (D-69, D-73)
#   make OPENBLAS=0      build without the OpenBLAS reference variant
#   make OPENMP=0        serial-only build (OpenMP pragmas ignored)
#   make BUILD=build-x86 ARCH="-arch x86_64 -mavx2 -mfma" OPENMP=0 OPENBLAS=0
#                        x86-64 AVX2 build on Apple Silicon (runs under Rosetta 2)
#
# Linux / ARC: load a recent GCC first; if OpenBLAS is not on the default
# search path, pass OPENBLAS_DIR=/path/to/openblas (with include/ and lib/).

UNAME_S := $(shell uname -s)

CXX      ?= c++
BUILD    ?= build
ARCH     ?= -march=native
OPT      ?= -O3
# -ffp-contract=fast: allow FMA contraction on every compiler. GCC disables it
# in ISO mode (-std=c++17), clang enables it; making it explicit keeps the FP32
# kernels comparable across the Mac and ARC (see decisions.md).
BASEFLAGS = $(OPT) $(ARCH) -std=c++17 -ffp-contract=fast -g -Wall -Wextra

OPENMP   ?= 1
OPENBLAS ?= 1

ifeq ($(OPENMP),1)
  ifeq ($(UNAME_S),Darwin)
    LIBOMP_DIR ?= $(shell brew --prefix libomp 2>/dev/null)
    OMP_CFLAGS  = -Xpreprocessor -fopenmp -I$(LIBOMP_DIR)/include
    OMP_LIBS    = -L$(LIBOMP_DIR)/lib -lomp -Wl,-rpath,$(LIBOMP_DIR)/lib
  else
    OMP_CFLAGS  = -fopenmp
    OMP_LIBS    = -fopenmp
  endif
endif

ifeq ($(OPENBLAS),1)
  ifeq ($(UNAME_S),Darwin)
    OPENBLAS_DIR ?= $(shell brew --prefix openblas 2>/dev/null)
  endif
  ifneq ($(OPENBLAS_DIR),)
    BLAS_CFLAGS = -DHAVE_OPENBLAS -I$(OPENBLAS_DIR)/include
    BLAS_LIBS   = -L$(OPENBLAS_DIR)/lib -lopenblas -Wl,-rpath,$(OPENBLAS_DIR)/lib
  else
    BLAS_CFLAGS = -DHAVE_OPENBLAS
    BLAS_LIBS   = -lopenblas
  endif
endif

ALL_CXXFLAGS = $(BASEFLAGS) $(OMP_CFLAGS) $(BLAS_CFLAGS) -Iinclude -I$(BUILD)
LDLIBS       = $(OMP_LIBS) $(BLAS_LIBS) -lm

LIB_SRCS  = src/gemm_basic.cpp src/gemm_midterm.cpp src/gemm_int8_opt.cpp src/quant.cpp src/ffn.cpp src/io.cpp src/sysinfo.cpp src/numa_report.cpp
LIB_OBJS  = $(LIB_SRCS:src/%.cpp=$(BUILD)/%.o)
HEADERS   = $(wildcard include/*.h) $(BUILD)/build_info.h

.PHONY: all test lib clean FORCE
TOOLS = $(BUILD)/ffn_bench $(BUILD)/ffn_test $(BUILD)/ffn_accuracy $(BUILD)/ffn_peak $(BUILD)/ffn_membw $(BUILD)/ffn_coldread
ifeq ($(OPENMP),1)
  TOOLS += $(BUILD)/stream
endif
all: $(TOOLS)

$(BUILD)/ffn_bench: $(LIB_OBJS) $(BUILD)/bench_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_test: $(LIB_OBJS) $(BUILD)/test_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_accuracy: $(LIB_OBJS) $(BUILD)/accuracy_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_peak: $(LIB_OBJS) $(BUILD)/peak_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_membw: $(LIB_OBJS) $(BUILD)/membw_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_coldread: $(LIB_OBJS) $(BUILD)/coldread_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

# The course's STREAM (midterm_ref/tools/stream.c, unchanged; decisions.md D-49). CC: a C compiler
# with OpenMP (ARC jobs export CC=gcc from the gnu12 module).
$(BUILD)/stream: midterm_ref/tools/stream.c | $(BUILD)
	$(CC) $(OPT) $(ARCH) $(OMP_CFLAGS) -o $@ $< $(OMP_LIBS)

$(BUILD)/%.o: src/%.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -c -o $@ $<

# Shared library (D-69): the library sources plus the C interface, compiled position-independent into
# $(BUILD)/pic/ so the executables above keep the flags they were measured with.
SOEXT        = $(if $(filter Darwin,$(UNAME_S)),dylib,so)
LIB_OMP_LIBS ?= $(OMP_LIBS)
PIC_OBJS     = $(LIB_SRCS:src/%.cpp=$(BUILD)/pic/%.o) $(BUILD)/pic/ffn_capi.o
lib: $(BUILD)/libffn.$(SOEXT)

# Linked with $(BASEFLAGS), not $(ALL_CXXFLAGS): GCC's -fopenmp at link time adds the compiler's own libgomp,
# which would defeat LIB_OMP_LIBS. The default (LIB_OMP_LIBS = OMP_LIBS) is unchanged (D-73).
$(BUILD)/libffn.$(SOEXT): $(PIC_OBJS)
	$(CXX) $(BASEFLAGS) -fPIC -shared -o $@ $^ $(LIB_OMP_LIBS) $(BLAS_LIBS) -lm

$(BUILD)/pic/%.o: src/%.cpp $(HEADERS) | $(BUILD)
	@mkdir -p $(BUILD)/pic
	$(CXX) $(ALL_CXXFLAGS) -fPIC -c -o $@ $<

# Compiler and flags are baked into the binaries and printed with every run.
# The header is rewritten only when they change, so it does not force rebuilds.
$(BUILD)/build_info.h: FORCE | $(BUILD)
	@printf '#define FFN_CXX "%s"\n#define FFN_CXXFLAGS "%s"\n' "$(CXX)" "$(ALL_CXXFLAGS)" > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

$(BUILD):
	@mkdir -p $(BUILD)

test: $(BUILD)/ffn_test
	"$(abspath $(BUILD)/ffn_test)"

clean:
	rm -rf $(BUILD)
