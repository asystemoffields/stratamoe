CXX      := g++
CXXFLAGS := -O3 -march=native -mavx2 -mfma -mf16c -pthread -std=c++20 -Wall -Wextra -Wno-unused-result

BIN_DIR  := bin

.PHONY: all clean test

all: $(BIN_DIR)/stmoe_pack $(BIN_DIR)/stratamoe_engine $(BIN_DIR)/test_correctness $(BIN_DIR)/bench_hw

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/stmoe_pack: tools/stmoe_pack.cpp include/stmoe_format.hpp include/quant_kernels.hpp include/bitplane_kernels.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) tools/stmoe_pack.cpp -o $@

$(BIN_DIR)/stratamoe_engine: src/stratamoe_engine.cpp include/stmoe_format.hpp include/quant_kernels.hpp include/io_uring_engine.hpp include/expert_cache.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) src/stratamoe_engine.cpp -o $@

$(BIN_DIR)/test_correctness: tests/test_correctness.cpp include/stmoe_format.hpp include/quant_kernels.hpp include/bitplane_kernels.hpp include/io_uring_engine.hpp include/expert_cache.hpp include/bitplane_cache.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) tests/test_correctness.cpp -o $@

$(BIN_DIR)/bench_hw: bench/bench_hw.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) bench/bench_hw.cpp -o $@

test: $(BIN_DIR)/stmoe_pack $(BIN_DIR)/test_correctness
	mkdir -p .test_tmp
	$(BIN_DIR)/test_correctness $(BIN_DIR)/stmoe_pack .test_tmp
	rm -rf .test_tmp

clean:
	rm -rf $(BIN_DIR)
