# mangaupscale

Point it at a comic archive and get every page back 4x sharper:
.cbz, .zip, .cbr, .rar, .cb7, .7z, .cbt, .tar, .gz. Uses the
IllustrationJaNai V3 detail model on the fastest device it can find:
NVIDIA/ROCm CUDA, Intel XPU, Apple Silicon (MPS), DirectML, or CPU.

## Install

```
git clone https://github.com/markoshaq/mangaupscale
cd mangaupscale
python install.py
```

Needs Python 3.9+. The installer creates `.venv`, detects your gpu
and installs the right torch build (PyPI cuda wheels for NVIDIA,
ROCm wheels for AMD on Linux, torch-directml for other Windows
gpus), downloads the model into `models/` and verifies its checksum,
puts a `mangaupscale` launcher in `~/.local/bin`, and times your
hardware once so you see what it picked.

## Run it

```
mangaupscale book.cbz
```

Or from the repo: `./mangaupscale book.cbz` on macOS/Linux,
`mangaupscale.bat book.cbz` on Windows, `uv run mangaupscale.py
book.cbz` anywhere uv is installed. Output lands next to the input
as `book.4x.cbz`; `-o out.cbz` picks the name and `--model` points at
other spandrel models.

The first run on a machine times every device torch sees plus a batch
and tile sweep, which takes minutes on slow hardware. The result is
cached in the user cache dir (`~/Library/Caches/mangaupscale` on
macOS, `~/.cache/mangaupscale` on Linux, `%LOCALAPPDATA%\mangaupscale`
on Windows) and reused until torch, the model or the margin changes.
A removed gpu heals itself (the worker notices and re-times); a new
one waits for `--reprobe`.

A folder works too: `mangaupscale ./manga/` upscales every archive
inside in name order and prints a time estimate for the whole queue
first. A bad file is reported and skipped; finished `.4x.cbz` outputs
are detected and skipped on rerun, so the same command doubles as the
resume path. Non-zip archives get extracted once for the scan and once
for the upscale itself; already-finished books skip both.

## Options

- `--pages 10-40` upscales a slice (1-based, archive order), handy
  for a test run on a big book.
- `--device auto|cpu|mps|cuda|xpu|dml` picks the hardware. `auto`
  times every device torch sees (each NVIDIA/ROCm gpu, Intel gpu,
  Apple Silicon, DirectML gpu, cpu) plus a batch and tile sweep,
  then runs the fastest.
- `--quality N` sets jpeg quality 1-100 (default 95).
- `--margin N` sets tile context in px (default 8); raise it if pages
  show seams.
- `--password` decrypts encrypted archives and passes through to
  rar/7z extractors.
- `--jpeg-png` encodes png pages as jpeg too; default keeps them
  lossless. Non-image files (ComicInfo.xml etc.) pass through either
  way.
- `--quiet` hides per-page progress. `--dry-run` prints the plan and
  exits. `--fresh` discards staged progress. `--reprobe` re-times the
  devices instead of using the cache.

## Interrupting and resuming

Interrupt it whenever. Finished pages stage in `<output>.staging/`
with a `manifest.jsonl` index, then zip into `<output>.partial`
renamed on success. Rerun the same command to resume where it left
off; `--fresh` starts over. Pages write ZIP_STORED so the cbz reads
fast in any reader. Staged pages follow the book if you move the
folder. A rerun with different settings (quality, margin, pages,
model) stops with a message instead of discarding them, and a
finished output only counts as finished when the settings match too.
An unreadable staging manifest stops the run the same way rather
than guessing.

The upscale runs in a worker process. If the gpu starts returning NaN
or slows to a crawl, the worker exits and a new one resumes from the
staged pages. A page that still fails in a new process is retried in
fp32, then on cpu, then copied as-is. On macOS the run holds off idle
sleep (closing the lid still sleeps).

Two simultaneous runs pointed at the same output are not guarded
against: they share one staging dir and trip over each other. Point
them at different folders.

## Before you run

- rar/7z/tar/gz need one extractor on PATH: `unar`, `unrar`, `rar`,
  `7z`/`7zz`/`7za`, `bsdtar`, or `tar` (macOS/Windows ship `tar`).
  Format comes from magic bytes, not the extension. PDFs are rejected.
- Page order follows the archive: zip keeps central-directory order,
  extracted formats fall back to filename sort since extraction loses
  the stored order.
- Transparency is flattened onto white before upscaling; the model is
  3-channel.
- Manual setup instead of `install.py`: `pip install -r
  requirements.txt` covers NVIDIA, Intel and Apple Silicon. AMD needs
  an extra step: ROCm torch on Linux
  (`pip install torch --index-url https://download.pytorch.org/whl/rocm6.4`),
  `torch-directml` on Windows (it pins an older torch; that is fine).
  `MANGAUPSCALE_ROCM` overrides the ROCm index in install.py.
- The model lives in `models/` (gitignored). install.py fetches it;
  by hand, it is `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors`
  from OpenModelDB or HuggingFace.

Reading the output? [MCBMreader](https://github.com/markoshaq/MCBMreader)
opens cbz/cbr/rar/7z/tar/pdf in the browser.

## License

MIT; see [LICENSE](LICENSE).
