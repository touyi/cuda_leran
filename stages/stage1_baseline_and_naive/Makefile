CXX       := g++
NVCC      := nvcc
ARCH      := sm_86
BUILD_DIR := build

CXXFLAGS  := -std=c++17 -O3 -fopenmp -I../common
ifeq ($(DEBUG), 1)
    NVCCFLAGS := -std=c++17 -O0 -g -G -arch=$(ARCH) -I../common
else
    NVCCFLAGS := -std=c++17 -O3 -lineinfo -arch=$(ARCH) -I../common
endif

CPP_TARGETS := v0_cpu_baseline
CU_TARGETS  := v1_cuda_naive
TARGETS     := $(CPP_TARGETS) $(CU_TARGETS)

.PHONY: all clean $(TARGETS)

all: $(addprefix $(BUILD_DIR)/, $(TARGETS))

$(TARGETS): %: $(BUILD_DIR)/%

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: %.cpp $(wildcard *.h *.hpp ../common/*.cuh) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/%: %.cu $(wildcard *.cuh ../common/*.cuh) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
