UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS ?= -mcpu=apple-m1
  else
    ARCH_FLAGS ?= -march=native
  endif
else
  CXX ?= g++
  ARCH_FLAGS ?= -march=native
endif

CXXFLAGS := -O3 $(ARCH_FLAGS) -pthread -std=c++20 -Wall -Wextra -Wno-unused-result $(EXTRA_CXXFLAGS)

BIN_DIR  := bin
HDRS     := include/strata_platform.hpp include/stmoe_format.hpp include/quant_kernels.hpp \
            include/bitplane_kernels.hpp include/io_uring_engine.hpp include/expert_cache.hpp \
            include/bitplane_cache.hpp

.PHONY: all clean test test-scalar test-pread

all: $(BIN_DIR)/stmoe_pack $(BIN_DIR)/test_correctness

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/stmoe_pack: tools/stmoe_pack.cpp $(HDRS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) tools/stmoe_pack.cpp -o $@

$(BIN_DIR)/test_correctness: tests/test_correctness.cpp $(HDRS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) tests/test_correctness.cpp -o $@

$(BIN_DIR)/stratamoe_engine: src/stratamoe_engine.cpp $(HDRS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) src/stratamoe_engine.cpp -o $@

$(BIN_DIR)/bench_hw: bench/bench_hw.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) bench/bench_hw.cpp -o $@

test: $(BIN_DIR)/stmoe_pack $(BIN_DIR)/test_correctness
	mkdir -p .test_tmp
	$(BIN_DIR)/test_correctness $(BIN_DIR)/stmoe_pack .test_tmp
	rm -rf .test_tmp

test-scalar: | $(BIN_DIR)
	$(CXX) -O3 -pthread -std=c++20 -DSTRATAMOE_FORCE_SCALAR -Wall -Wextra -Wno-unused-result tools/stmoe_pack.cpp -o $(BIN_DIR)/stmoe_pack_scalar
	$(CXX) -O3 -pthread -std=c++20 -DSTRATAMOE_FORCE_SCALAR -Wall -Wextra -Wno-unused-result tests/test_correctness.cpp -o $(BIN_DIR)/test_correctness_scalar
	mkdir -p .test_tmp_scalar
	$(BIN_DIR)/test_correctness_scalar $(BIN_DIR)/stmoe_pack_scalar .test_tmp_scalar
	rm -rf .test_tmp_scalar $(BIN_DIR)/stmoe_pack_scalar $(BIN_DIR)/test_correctness_scalar

test-pread: | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -DSTRATAMOE_FORCE_PREAD_IO tools/stmoe_pack.cpp -o $(BIN_DIR)/stmoe_pack_pread
	$(CXX) $(CXXFLAGS) -DSTRATAMOE_FORCE_PREAD_IO tests/test_correctness.cpp -o $(BIN_DIR)/test_correctness_pread
	mkdir -p .test_tmp_pread
	$(BIN_DIR)/test_correctness_pread $(BIN_DIR)/stmoe_pack_pread .test_tmp_pread
	rm -rf .test_tmp_pread $(BIN_DIR)/stmoe_pack_pread $(BIN_DIR)/test_correctness_pread

clean:
	rm -rf $(BIN_DIR)
