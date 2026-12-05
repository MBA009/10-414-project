# Builds the sparse kernel extensions into python/needle/sparse/, where kernels.py imports them.
#   make        -> CPU backend, plus the CUDA backend if nvcc is on PATH
#   make cpu    -> CPU backend only
#   make cuda   -> CUDA backend only (override the GPU arch with: make cuda NVCC_ARCH=sm_75)
#   make clean
PYTHON    ?= python3
OUT_DIR   := python/needle/sparse
EXT       := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYINCLUDE := $(shell $(PYTHON) -m pybind11 --includes)
NVCC      ?= nvcc
NVCC_ARCH ?= native

CPU_LIB  := $(OUT_DIR)/sparse_backend_cpu$(EXT)
CUDA_LIB := $(OUT_DIR)/sparse_backend_cuda$(EXT)

.PHONY: all cpu cuda clean

all: cpu
	@if command -v $(NVCC) >/dev/null 2>&1; then $(MAKE) --no-print-directory cuda; \
	else echo "nvcc not found: skipping the CUDA backend"; fi

cpu: $(CPU_LIB)
cuda: $(CUDA_LIB)

$(CPU_LIB): src/sparse_backend_cpu.cc
	c++ -O3 -march=native -std=c++14 -fopenmp -shared -fPIC -fvisibility=hidden $(PYINCLUDE) $< -o $@

$(CUDA_LIB): src/sparse_backend_cuda.cu
	$(NVCC) -O3 -std=c++14 -arch=$(NVCC_ARCH) -shared -Xcompiler -fPIC,-fvisibility=hidden \
		$(PYINCLUDE) $< -o $@

clean:
	rm -f $(CPU_LIB) $(CUDA_LIB)