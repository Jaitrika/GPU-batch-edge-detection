# GPU Batch Edge Detection (CUDA at Scale course project)

`edge_batch` finds edges in a whole folder of images in **one run** on the GPU.
It processes all 500 images of the Berkeley BSDS500 dataset and writes one
binary edge map (PNG) per image, plus per-image timings and a run summary.

## Pipeline

For every image:

1. **Load** JPEG/PNG on the CPU as 3-channel RGB (`stb_image`).
2. **Upload** to the GPU into reusable pitched buffers. Buffers are allocated
   once and only grown when a larger image arrives.
3. **Grayscale** with NPP `nppiRGBToGray_8u_C3C1R_Ctx`.
4. **Gaussian blur 5x5** with NPP `nppiFilterGaussBorder_8u_C1R_Ctx`
   (replicate border).
5. **Sobel magnitude + threshold**: `|gx| + |gy| >= T` gives 255, else 0.
   Two backends:
   - `cuda`: our own kernel, `src/sobel_kernel.cu` (one thread per pixel,
     clamped reads = replicate border, integer arithmetic).
   - `npp`: `nppiFilterSobelHorizBorder_8u16s` and `...VertBorder_8u16s`
     (replicate border), `nppiAbs_16s`, `nppiAdd_16s` (no saturation possible:
     the sum is at most 2040), `nppiCompareC_16s` with `>=`.
6. **Download** the edge map and **save** it as PNG (`stb_image_write`).

`--verify` runs both backends on every image and counts pixels that differ.
GPU compute time (steps 3 to 5) is measured with CUDA events; upload and
download synchronize the stream before the host timer stops. The first image
is a warm-up and is excluded from averages and throughput.

All NPP calls use the `_Ctx` variants (stream context filled by hand), which
exist since CUDA 10.1 and are the only ones left in newer CUDA releases.

## Requirements

- NVIDIA GPU, CUDA Toolkit 11 or newer with NPP (`nvcc`, `libnpp*`)
- `make`, `git` (to fetch the dataset), a C++17 host compiler
- Optional for `make lint`: `clang-format`, `cpplint`

See `INSTALL` for step-by-step setup.

## Build

    make            # builds bin/edge_batch
    make lint       # clang-format (Google) check + cpplint on src/
    make clean
    make help

Set `GENCODE="-arch=sm_XX"` to target a specific GPU, `NVCC=...` to choose
the compiler.

## Run

    ./run.sh

`run.sh` downloads BSDS500 into `data/` if needed (`scripts/get_data.sh`),
builds, then writes to `results/`: `nvidia_smi.txt`, a full 500-image run for
each backend (`run_cuda.log`, `run_npp.log`, `timings_*.csv`), a `--verify` run
(`run_verify.log`), and five input/output pairs in `results/samples/`.

Single run:

    bin/edge_batch --input data --output output/cuda --backend cuda --csv t.csv

## Command-line flags

| Flag | Meaning | Default |
|------|---------|---------|
| `--input DIR` | Folder of `.jpg`/`.jpeg`/`.png` images (required) | - |
| `--output DIR` | Folder for edge maps, created if missing (required) | - |
| `--backend cuda\|npp` | Sobel + threshold implementation | `cuda` |
| `--threshold N` | Edge if `\|gx\|+\|gy\| >= N`, 0 to 2040 | `100` |
| `--limit N` | Process at most N images (sorted by name) | all |
| `--csv FILE` | Per-image timings (load, upload, gpu, download, save, diff) | off |
| `--verify` | Also run the other backend, report differing pixels | off |
| `--help` | Show usage | |

Bad or unknown arguments print the usage and exit with code 2. Unreadable
images are skipped with a warning and counted as failed.

Output: a header (GPU, CUDA runtime, NPP version, settings), one line per image
such as `[ 37/500] 100075.jpg 481x321 gpu=0.12ms`, and a summary with images
processed/failed, total megapixels, per-stage totals and averages, images per
second and (with `--verify`) differing pixels.

## Layout

    src/main.cc               argument parsing, batch loop, summary
    src/pipeline.{h,cc}       NPP stages, reusable device buffers, timing
    src/sobel_kernel.{h,cu}   custom CUDA Sobel + threshold kernel
    src/image_io.{h,cc}       stb wrappers, directory listing
    lib/                      stb_image.h, stb_image_write.h (nothings/stb)
    scripts/get_data.sh       fetches the 500 BSDS500 JPEGs into data/
    results/                  logs, timings CSV, sample inputs and outputs
    Makefile, run.sh, INSTALL, DESCRIPTION.md

## Results

TODO: fill in from `results/run_*.log` after the lab run. Do not edit by hand
before real logs exist.

| Backend | Images | Failed | Megapixels | GPU avg ms/img | Images/s | Differing pixels |
|---------|--------|--------|------------|----------------|----------|------------------|
| cuda    | TODO   | TODO   | TODO       | TODO           | TODO     | -                |
| npp     | TODO   | TODO   | TODO       | TODO           | TODO     | -                |
| verify  | TODO   | TODO   | TODO       | TODO           | TODO     | TODO             |

GPU: TODO (see `results/nvidia_smi.txt`).

## Credits

- Dataset: BSDS500, Berkeley Segmentation Data Set and Benchmarks 500,
  P. Arbelaez, M. Maire, C. Fowlkes, J. Malik, "Contour Detection and
  Hierarchical Image Segmentation", IEEE TPAMI 2011. Fetched from
  https://github.com/BIDS/BSDS500.
- `stb_image` and `stb_image_write` by Sean Barrett (public domain),
  https://github.com/nothings/stb.
- Repository layout based on the Coursera CUDA at Scale course project
  template.
