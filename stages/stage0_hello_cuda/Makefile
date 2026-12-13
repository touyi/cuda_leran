NVCC      := nvcc
ARCH      := sm_86
BUILD_DIR := build
TARGETS   := device_query vector_add

# 默认 Release + 行号信息（便于 nsys/ncu 剖析）；使用 `make DEBUG=1` 可切到 cuda-gdb 调试模式
ifeq ($(DEBUG), 1)
    NVCCFLAGS := -std=c++17 -O0 -g -G -arch=$(ARCH) -I../common
else
    NVCCFLAGS := -std=c++17 -O3 -lineinfo -arch=$(ARCH) -I../common
endif

.PHONY: all clean $(TARGETS)

all: $(addprefix $(BUILD_DIR)/, $(TARGETS))

# 允许直接 `make device_query` 或 `make vector_add` 单独编译
$(TARGETS): %: $(BUILD_DIR)/%

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: %.cu $(wildcard *.cuh ../common/*.cuh) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
