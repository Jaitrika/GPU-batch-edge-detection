# GPU batch edge detection (CUDA + NPP).

NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17
# Optional, e.g. GENCODE="-arch=sm_75". Empty uses nvcc's default target.
GENCODE ?=
CPPFLAGS := -I.
# Only the NPP libraries used: core, color conversion, filtering,
# arithmetic (Abs, Add), threshold and compare (CompareC).
LDLIBS := -lnppc -lnppicc -lnppif -lnppial -lnppitc

CPPLINT ?= cpplint
CLANG_FORMAT ?= clang-format

TARGET := bin/edge_batch
OBJ_DIR := bin/obj
SRC := src/main.cc src/pipeline.cc src/image_io.cc src/sobel_kernel.cu
HDR := src/pipeline.h src/image_io.h src/sobel_kernel.h
OBJ := $(patsubst src/%,$(OBJ_DIR)/%.o,$(SRC))

.PHONY: all clean lint help

all: $(TARGET)

$(TARGET): $(OBJ)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) -o $@ $^ $(LDLIBS)

$(OBJ_DIR)/%.cc.o: src/%.cc $(HDR)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) -x c++ -c $< -o $@

$(OBJ_DIR)/%.cu.o: src/%.cu $(HDR)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $(CPPFLAGS) -c $< -o $@

lint:
	$(CLANG_FORMAT) --style=file --dry-run --Werror $(SRC) $(HDR)
	$(CPPLINT) --repository=. --extensions=cc,h,cu $(SRC) $(HDR)

clean:
	rm -rf bin

help:
	@echo "Targets:"
	@echo "  all    build $(TARGET) (default)"
	@echo "  clean  remove bin/"
	@echo "  lint   clang-format (Google) check and cpplint on src/"
	@echo "  help   show this message"
	@echo "Variables: NVCC=$(NVCC) NVCCFLAGS='$(NVCCFLAGS)' GENCODE='$(GENCODE)'"
