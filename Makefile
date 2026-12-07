BUILD_DIR ?= build
CUDA      ?= AUTO
ARCH      ?= sm_120f
GEN       := $(shell command -v ninja >/dev/null 2>&1 && echo -GNinja || echo "")
STAMP     := $(if $(GEN),$(BUILD_DIR)/build.ninja,$(BUILD_DIR)/Makefile)

.PHONY: all build test bench clean info

all: build

$(STAMP): CMakeLists.txt
	cmake -B $(BUILD_DIR) $(GEN) \
		-DCMAKE_BUILD_TYPE=Release \
		-DGLITTER_CUDA=$(CUDA) \
		-DGLITTER_CUDA_ARCH=$(ARCH)

build: $(STAMP)
	cmake --build $(BUILD_DIR) --parallel

test: build
	./$(BUILD_DIR)/glitter_tests

bench: build
	./$(BUILD_DIR)/glitter bench

info: build
	./$(BUILD_DIR)/glitter info

clean:
	rm -rf $(BUILD_DIR)
