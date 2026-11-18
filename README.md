# mangaupscale

Point it at a comic archive and get every page back 4x sharper:
.cbz, .zip, .cbr, .rar, .cb7, .7z, .cbt, .tar, .gz. Uses the
IllustrationJaNai V3 detail model on CUDA, Apple Silicon (MPS), or CPU.

## Run it

Install [uv](https://docs.astral.sh/uv/), put the model file in
`models/` (gitignored):

```
4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors
```

(find it on OpenModelDB), then:

```
uv run mangaupscale.py book.cbz
```

First run pulls the Python deps. Output lands next to the input as
`book.4x.cbz`; `-o out.cbz` picks the name. With pip instead:
`pip install -r requirements.txt`, then `python mangaupscale.py book.cbz`.
`--model` points at other spandrel models.

A folder works too: `uv run mangaupscale.py ./manga/` upscales every
archive inside in name order and prints a time estimate for the whole
queue first. A bad file is reported and skipped; finished `.4x.cbz`
outputs are detected and skipped on rerun, so the same command doubles
as the resume path.

## Options

- `--pages 10-40` upscales a slice (1-based, archive order), handy for
  a test run on a big book.
- `--device auto|cpu|mps|cuda` picks the hardware.
- `--quality N` sets jpeg quality 1-100 (default 95).
- `--margin N` sets tile context in px (default 8); raise it if pages
  show seams.
- `--password` decrypts encrypted zips and passes through to rar/7z
  extractors.
- `--jpeg-png` encodes png pages as jpeg too; default keeps them
  lossless. Non-image files (ComicInfo.xml etc.) pass through either
  way.
- `--quiet` hides per-page progress, `--dry-run` prints the plan and
  exits.

Interrupt it whenever: finished pages stage in `<output>.staging/`
with a `manifest.jsonl` index, then zip into `<output>.partial`
renamed on success. Rerun the same command to resume where it left
off; `--fresh` starts over. Pages write ZIP_STORED so the cbz reads
fast in any reader. Staged pages follow the book if you move the
folder. A rerun with different settings (quality, margin, pages,
model) stops with a message instead of discarding them.

Long runs look after themselves. The upscale runs in a worker process.
If the GPU starts returning NaN or slows to a crawl, the worker exits
and a new one resumes from the staged pages. A page that still fails
in a new process is retried in fp32, then on CPU, then copied as-is.
On macOS the run holds off idle sleep (closing the lid still sleeps).

## Before you run

- rar/7z/tar/gz need one extractor on PATH: `unar`, `unrar`, `rar`,
  `7z`, `bsdtar`, or `tar` (macOS/Windows ship `tar`). Format comes
  from magic bytes, not the extension. PDFs are rejected.
- Page order follows the archive: zip keeps central-directory order,
  extracted formats fall back to filename sort since extraction loses
  the stored order.
- NVIDIA: PyPI `torch` is CPU only. For CUDA install torch from the
  PyTorch index first:
  `pip install torch --index-url https://download.pytorch.org/whl/cu126`

Reading the output? [MCBMreader](https://github.com/markoshaq/MCBMR)
opens cbz/cbr/rar/7z/tar/pdf in the browser.
