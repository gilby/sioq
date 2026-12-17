UNAME_S  := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  CC ?= clang
else
  CC ?= cc
endif

CFLAGS      := -O3 -std=c11 -Wall -Wextra -Werror -Iinclude -fPIC
CFLAGS_TEST := -O2 -g -std=c11 -Wall -Wextra -Werror -Iinclude -fsanitize=address,undefined -fno-omit-frame-pointer

ifeq ($(UNAME_S),Darwin)
  LDFLAGS      := -lm -framework Accelerate
  LDFLAGS_TEST := -fsanitize=address,undefined -lm -framework Accelerate
  OBJCFLAGS    := -O2 -fobjc-arc -Wall -Wextra -Iinclude
  METAL_LD     := -framework Metal -framework Foundation
  SHLIB_EXT    := dylib
  SHLIB_FLAGS  := -shared
  PLATFORM_ALL := gpu-host gpu-enc
else
  CFLAGS       += -D_POSIX_C_SOURCE=200809L
  CFLAGS_TEST  += -D_POSIX_C_SOURCE=200809L
  LDFLAGS      := -lm
  LDFLAGS_TEST := -fsanitize=address,undefined -lm
  SHLIB_EXT    := so
  SHLIB_FLAGS  := -shared
  PLATFORM_ALL :=
endif

BUILD    := build
CORE_SRC := src/core/sioq_format.c \
            src/core/sioq_kv_cache.c \
            src/core/sioq_math.c \
            src/core/sioq_v093_codecs.c \
            src/core/sioq_tp.c \
            src/encoder/sioq_trellis.c \
            src/encoder/sioq_hessian.c \
            src/packers/sioq_ue8m0.c \
            src/packers/sioq_tans.c \
            src/runtime/sioq_scheduler.c

CORE_OBJ      := $(patsubst src/%.c,$(BUILD)/%.o,$(CORE_SRC))
CORE_OBJ_ASAN := $(patsubst src/%.c,$(BUILD)/asan/%.o,$(CORE_SRC))
LIBA          := $(BUILD)/libsioq.a
LIBA_ASAN     := $(BUILD)/asan/libsioq_asan.a
LIBDYLIB      := $(BUILD)/libsioq.$(SHLIB_EXT)
GPUDYLIB      := $(BUILD)/libsioq_gpu.$(SHLIB_EXT)
TESTGPU       := $(BUILD)/test_gpu_enc
NVCC          ?= nvcc
CUDA_ARCH     ?= sm_121a

TESTS    := $(BUILD)/test_format_and_math \
            $(BUILD)/test_kv_cache \
            $(BUILD)/test_v08_and_kv \
            $(BUILD)/test_v09_unified \
            $(BUILD)/test_v092_dynamoe \
            $(BUILD)/test_v093_codecs \
            $(BUILD)/test_trellis_and_hessian \
            $(BUILD)/test_packers \
            $(BUILD)/test_scheduler \
            $(BUILD)/test_tp2_parity \
            $(BUILD)/test_p5_packer

BENCH    := $(BUILD)/bench_cpu_suite
GPUBENCH := $(BUILD)/sioq_gpu_bench
V09NAX   := $(BUILD)/sioq_v09_nax_bench

.PHONY: all lib test check-privacy bench gpu-host gpu-enc clean

all: lib $(TESTS) $(BENCH) $(PLATFORM_ALL)

$(BUILD)/%.o: src/%.c include/*.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/asan/%.o: src/%.c include/*.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_TEST) -c $< -o $@

lib: $(LIBA) $(LIBDYLIB)

$(LIBA): $(CORE_OBJ)
	ar rcs $@ $^

$(LIBA_ASAN): $(CORE_OBJ_ASAN)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(LIBDYLIB): $(CORE_OBJ)
	$(CC) $(SHLIB_FLAGS) -o $@ $^ $(LDFLAGS)

$(BUILD)/test_v09_unified: tests/test_v09_unified.c vulkan/sioq_vulkan.c vulkan/sioq_vulkan.h $(LIBA_ASAN)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS_TEST) -Ivulkan tests/test_v09_unified.c vulkan/sioq_vulkan.c $(LIBA_ASAN) -o $@ $(LDFLAGS_TEST)

$(BUILD)/test_%: tests/test_%.c $(LIBA_ASAN)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS_TEST) $< $(LIBA_ASAN) -o $@ $(LDFLAGS_TEST)

$(BENCH): bench/bench_cpu_suite.c $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $< $(LIBA) -o $@ $(LDFLAGS)

gpu-host: $(GPUBENCH) $(V09NAX)

$(V09NAX): metal/host/sioq_v09_nax_bench.m $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(OBJCFLAGS) $< $(LIBA) -o $@ $(METAL_LD) $(LDFLAGS)

$(GPUBENCH): metal/host/sioq_gpu_bench.m $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(OBJCFLAGS) $< $(LIBA) -o $@ $(METAL_LD) $(LDFLAGS)

gpu-enc: $(GPUDYLIB) $(TESTGPU)

ifeq ($(UNAME_S),Darwin)
$(GPUDYLIB): metal/host/sioq_gpu_enc.m include/sioq_gpu_enc.h $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(OBJCFLAGS) -fPIC -shared -Wl,-install_name,@rpath/libsioq_gpu.dylib $< $(LIBA) -o $@ $(METAL_LD) $(LDFLAGS)

$(TESTGPU): tests/test_gpu_enc.c include/sioq_gpu_enc.h $(GPUDYLIB) $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $< $(LIBA) $(GPUDYLIB) -Wl,-rpath,@executable_path -o $@ $(LDFLAGS)
else
$(GPUDYLIB): cuda/sioq_gpu_enc.cu include/sioq_gpu_enc.h $(LIBA)
	@mkdir -p $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler -fPIC -shared $< $(LIBA) -o $@ -lm

$(TESTGPU): tests/test_gpu_enc.c include/sioq_gpu_enc.h $(GPUDYLIB) $(LIBA)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $< $(LIBA) $(GPUDYLIB) -Wl,-rpath,'$$ORIGIN' -o $@ $(LDFLAGS)
endif

test: $(TESTS) $(LIBDYLIB)
	@echo "=== Running SIOQ C Test Suite (ASan + UBSan) ==="
	$(BUILD)/test_format_and_math
	$(BUILD)/test_kv_cache
	$(BUILD)/test_v08_and_kv
	$(BUILD)/test_v09_unified
	$(BUILD)/test_v092_dynamoe
	$(BUILD)/test_v093_codecs
	$(BUILD)/test_trellis_and_hessian
	$(BUILD)/test_packers
	$(BUILD)/test_scheduler
	$(BUILD)/test_tp2_parity
	$(BUILD)/test_p5_packer
	@echo "=== Running SIOQ Spec <-> Header Sync CI Check ==="
	python3 tests/test_spec_sync.py
	@echo "=== Running SIOQ Python Planner & Converter Test Suite ==="
	python3 tests/test_planner_and_convert.py
	@echo "=== Running SIOQ Bench Unit Tests & Self-Test ==="
	python3 tests/test_sioq_bench.py
	./bench/sioq-bench self-test
	@echo "=== Running SIOQ Shared Zig Module Tests (if zig installed) ==="
	@if command -v zig >/dev/null 2>&1; then \
		zig test -lc zig/sioq_loader.zig && \
		zig test -lc zig/siokv_cache.zig && \
		zig test zig/sam_lookup.zig; \
	else \
		echo "zig not found in PATH; skipping Zig module tests"; \
	fi
	@echo "=== Running SIOQ Privacy & Publication Check ==="
	python3 tools/privacy_check.py
	@echo "=== ALL SIOQ TESTS PASSED ==="

check-privacy:
	python3 tools/privacy_check.py

bench: $(BENCH)
	$(BENCH)

clean:
	rm -rf $(BUILD)
