# Parallel and Quantized Transformer FFN Inference -- build
#
#   make                 build build/ffn_bench and build/ffn_test
#   make test            build and run the unit tests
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

LIB_SRCS  = src/gemm_basic.cpp src/gemm_midterm.cpp src/gemm_int8_opt.cpp src/quant.cpp src/ffn.cpp src/io.cpp src/sysinfo.cpp
LIB_OBJS  = $(LIB_SRCS:src/%.cpp=$(BUILD)/%.o)
HEADERS   = $(wildcard include/*.h) $(BUILD)/build_info.h

.PHONY: all test clean FORCE
all: $(BUILD)/ffn_bench $(BUILD)/ffn_test

$(BUILD)/ffn_bench: $(LIB_OBJS) $(BUILD)/bench_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/ffn_test: $(LIB_OBJS) $(BUILD)/test_main.o
	$(CXX) $(ALL_CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: src/%.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -c -o $@ $<

# Compiler and flags are baked into the binaries and printed with every run.
# The header is rewritten only when they change, so it does not force rebuilds.
$(BUILD)/build_info.h: FORCE | $(BUILD)
	@printf '#define FFN_CXX "%s"\n#define FFN_CXXFLAGS "%s"\n' "$(CXX)" "$(ALL_CXXFLAGS)" > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

$(BUILD):
	@mkdir -p $(BUILD)

test: $(BUILD)/ffn_test
	./$(BUILD)/ffn_test

clean:
	rm -rf $(BUILD)
