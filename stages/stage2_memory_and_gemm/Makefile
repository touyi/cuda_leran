NVCC      := nvcc
ARCH      := sm_86
BUILD_DIR := build

ifeq ($(DEBUG), 1)
    NVCCFLAGS := -std=c++17 -O0 -g -G -arch=$(ARCH) -I../common
else
    NVCCFLAGS := -std=c++17 -O3 -lineinfo -arch=$(ARCH) -I../common
endif

TARGETS := v2_coalesced v3_tiled_gemm exp_l2_cache exp_warp_div exp_bank_conflict

.PHONY: all clean $(TARGETS)

all: $(addprefix $(BUILD_DIR)/, $(TARGETS))

$(TARGETS): %: $(BUILD_DIR)/%

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: %.cu $(wildcard *.cuh ../common/*.cuh) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
