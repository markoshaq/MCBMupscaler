# MCBMupscaler

MCBMupscaler (Marko's Comic Book & Manga Upscaler) upscales every page
in a comic or manga archive 4x and writes a new `.cbz`. It uses the
IllustrationJaNai V3 detail model through spandrel.

Input formats: `.cbz`, `.zip`, `.cbr`, `.rar`, `.cb7`, `.7z`, `.cbt`,
`.tar`, `.gz`, `.tgz`.

Devices: NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon (MPS),
DirectML on Windows, or CPU.

It pairs with [MCBMreader](https://github.com/markoshaq/MCBMreader),
a browser-based reader for the finished books.

What it does:

- Upscales one archive or a folder of them.
- Picks the fastest local device after a one-time timing pass.
- Resumes interrupted runs from the last finished page.
- Keeps `ComicInfo.xml` and other non-image files in the output.

You need Python 3.9 or newer. The code is MIT; the default model is
CC BY-NC 4.0, which allows non-commercial use only and requires
attribution.

## Quickstart

### macOS or Linux

```sh
git clone https://github.com/markoshaq/MCBMupscaler.git
cd MCBMupscaler
python3 install.py
./mcbmupscaler book.cbz
```

### Windows

```bat
git clone https://github.com/markoshaq/MCBMupscaler.git
cd MCBMupscaler
py -3 install.py
.\mcbmupscaler.bat book.cbz
```

The installer creates `.venv`, picks the torch build for your gpu,
downloads the default model into `models/`, checks its SHA-256, and
times your hardware once; this can take minutes. On macOS and Linux
it also writes a `mcbmupscaler` launcher to `~/.local/bin`.

The finished file lands next to the input as `book.4x.cbz`.

## Usage

```sh
./mcbmupscaler book.cbz              # one archive
./mcbmupscaler ./manga/              # every archive in a folder
./mcbmupscaler book.cbr -o out.cbz   # choose the output name
./mcbmupscaler book.cbz --pages 1-5  # test a page range
```

On Windows, use `mcbmupscaler.bat` instead of `./mcbmupscaler`. If the
launcher is on your `PATH`, use `mcbmupscaler` from any directory.

A folder run processes its archives in natural name order and prints a
time estimate for the queue. A bad archive is reported and skipped.
Already finished `.4x.cbz` files are skipped on rerun.

Output pages are jpeg at quality 95 by default. PNG pages stay lossless
unless `--jpeg-png` is set. Non-image files such as `ComicInfo.xml`
pass through unchanged. Pages are stored without zip compression
because JPEG and PNG data is already compressed.

## Options

| Option | What it does |
| --- | --- |
| `-o`, `--output PATH` | Choose the output `.cbz` path. Not valid for folder input. |
| `--model PATH` | Use another spandrel model. |
| `--device auto\|cpu\|mps\|cuda\|xpu\|dml` | Pick the compute device. `auto` times the available devices and uses the fastest. |
| `--quality N` | Set jpeg quality from 1 to 100. Default: 95. |
| `--margin N` | Set tile context in pixels. Default: 8. Raise it if pages show seams. |
| `--pages A-B` | Upscale only pages A through B, 1-based in archive order. Applies to each input. |
| `--password PASSWORD` | Open encrypted zip, rar, or 7z archives. |
| `--jpeg-png` | Encode PNG pages as jpeg too. |
| `--quiet` | Hide per-page progress. |
| `--dry-run` | Print what would run without writing anything. |
| `--fresh` | Discard staged progress and start over. |
| `--reprobe` | Time the devices again instead of using the cache. |

## Interrupting and resuming

You can interrupt a run. Finished pages are already in
`<output>.staging/`, indexed by `manifest.jsonl`. Rerun the same command
and MCBMupscaler resumes where it stopped. When the book finishes, the
pages are zipped into `<output>.partial` and renamed to the final file.
A crash never leaves a partial cbz behind as if it were complete.

Completion depends on the input, page count, model, quality, margin,
page range, and PNG setting. If you rerun with different settings, the
old output or staging directory does not count as finished. Use
`--fresh` when you want to discard staged pages.

Do not point two simultaneous runs at the same output. They share one
staging directory and interfere with each other.

A page that cannot be decoded or upscaled is copied as-is when its
bytes can be read. The run reports it and continues.

A 4x book can be several times larger than the source archive. The run
checks free disk space as pages finish and again before writing the
output.

## Archive support

Zip-based formats (`.cbz`, `.zip`) are read directly. Rar, 7z, tar, and
gz inputs need one extractor on `PATH`: `unar`, `unrar`, `rar`, `7z`,
`7zz`, `7za`, `bsdtar`, or `tar`. macOS and Windows already ship `tar`.

The input format comes from magic bytes, not the extension. PDF input is
rejected. Zip pages keep central-directory order. Extracted formats use
natural filename order because extraction loses the stored order.

Transparent pixels are flattened onto white before upscaling. The model
takes three color channels.

## Hardware and setup details

Python 3.9 or newer is required.

`install.py` handles the torch differences:

- NVIDIA uses the CUDA wheels from PyPI.
- AMD on Linux uses the ROCm torch wheels.
- Windows systems without an NVIDIA gpu use torch-directml.
- Apple Silicon uses MPS in the standard macOS torch wheel.
- Intel XPU uses the standard torch wheel where supported.

The first run times each device torch can see, then sweeps batch and
tile sizes on the fastest one. This can take minutes on slow hardware.
The result is cached in `~/Library/Caches/mcbmupscaler` on macOS,
`~/.cache/mcbmupscaler` on Linux, and `%LOCALAPPDATA%\mcbmupscaler` on
Windows. Use `--reprobe` after changing hardware or drivers.

`MCBMUPSCALER_ROCM` changes the ROCm torch index used by `install.py`.
It defaults to `rocm6.4`.

### Manual installation

Use `install.py` when possible because it picks the torch build,
downloads the model, and checks it. To do it by hand:

```sh
pip install -r requirements.txt
python mcbmupscaler.py book.cbz
```

Put `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors` in
`models/` first. The installer downloads it from
[Hugging Face](https://huggingface.co/easygoing0114/AI_upscalers/resolve/main/4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors).

On AMD Linux, install ROCm torch before the rest:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
pip install -r requirements.txt
```

On Windows without an NVIDIA gpu, install `torch-directml` as well. It
pins an older torch version; that is expected.

With [uv](https://docs.astral.sh/uv/) installed and the model already in
`models/`, this also works without creating `.venv`:

```sh
uv run mcbmupscaler.py book.cbz
```

## Troubleshooting

- `missing model`: run `python install.py`, or put the exact model file
  in `models/`.
- `could not extract archive`: install `unar` or `7z`, or pass the
  archive password with `--password`.
- `staged progress was made with a different ...`: rerun with the old
  settings, or use `--fresh` to discard the staged pages.
- The wrong device was picked: force one with `--device`, or run
  `--reprobe` after a driver or hardware change.
- Nothing seems to happen on the first run: the one-time device timing
  can take minutes before the first page starts.

## Model and code licenses

The MCBMupscaler code is MIT licensed. See [LICENSE](LICENSE).

The default IllustrationJaNai weights are by
[the-database](https://github.com/the-database/MangaJaNai) and licensed
[CC BY-NC 4.0](https://github.com/the-database/MangaJaNai/blob/main/LICENSE).
They are downloaded at install time, not vendored in this repository.
That license requires attribution and allows non-commercial use only.
Review it before redistributing the weights or using them commercially.
