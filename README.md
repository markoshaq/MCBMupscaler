# mangaupscale

Upscale every page in a .cbz or .cbr 4x with the IllustrationJaNai V3 model.
Runs on CUDA, Apple Silicon (MPS), or CPU.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Put the model file in `models/`:
   `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors`
   (find it on OpenModelDB)

That is it. uv installs Python deps on first run.

## Usage

```
uv run mangaupscale.py book.cbz
uv run mangaupscale.py book.cbr -o out.cbz
```

Output is `book.4x.cbz` next to the input unless `-o` is given.

## Notes

- .cbz works out of the box. .cbr needs one extractor on PATH:
  `unar`, `unrar`, `rar`, `7z`, `bsdtar`, or `tar`
  (macOS and Windows already ship `tar`).
- NVIDIA: PyPI's `torch` is CPU only. For GPU speed install torch from the
  PyTorch index first:
  `pip install torch --index-url https://download.pytorch.org/whl/cu126`
- Prefer pip over uv? `pip install -r requirements.txt` does the same thing.
- Pages are written ZIP_STORED, so the output cbz reads fast in any reader.
