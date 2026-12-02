# SPDX-License-Identifier: Apache-2.0
BUILD_DIR ?= build
CUDA ?= AUTO
CUDA_ARCH ?= 120f
SPARKLES ?= qwen

.PHONY: all build test clean info bench

all: build

build:
	cmake -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release \
		-DGLITTER_CUDA=$(CUDA) -DGLITTER_CUDA_ARCH=$(CUDA_ARCH) \
		-DGLITTER_SPARKLES="$(SPARKLES)"
	cmake --build $(BUILD_DIR) --parallel

test: build
	./$(BUILD_DIR)/glitter_tests

info: build
	./$(BUILD_DIR)/glitter info

bench: build
	./$(BUILD_DIR)/glitter bench

clean:
	rm -rf $(BUILD_DIR)
