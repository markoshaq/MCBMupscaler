# AGENTS.md

## What this is

MCBMupscaler is a single-file CLI in `mcbmupscaler.py` that upscales
every page of a comic archive (.cbz/.zip/.cbr/.rar/.cb7/.7z/.cbt/.tar/.gz/.tgz)
4x with the IllustrationJaNai V3 detail model through spandrel.
Runs on CUDA (NVIDIA or AMD ROCm), Intel XPU, Apple Silicon (MPS),
DirectML (torch-directml, optional: any gpu on Windows), or CPU.
Companion project to the
MCBMreader comic reader.

## Run it

```bash
cd MCBMupscaler
python install.py          # once: venv, gpu torch, model, launcher
./mcbmupscaler book.cbz
./mcbmupscaler ./folder/   # every archive inside, in name order
```

Or without install.py: `uv run mcbmupscaler.py book.cbz`, or
`pip install -r requirements.txt` then `python mcbmupscaler.py book.cbz`.

The model file must sit in `models/` (gitignored):
`4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors`

`.rar`/`.7z`/`.tar`/`.gz` input needs one extractor on PATH: `unar`,
`unrar`, `rar`, `7z`/`7zz`/`7za`, `bsdtar`, or `tar` (macOS and Windows
already ship `tar`). Encrypted rar/7z get the password via `--password`
flag passthrough.

## Files

- `mcbmupscaler.py` - everything: arg parsing, archive in/out, staged
  tiled GPU upscale, rich progress display
- `install.py` - stdlib-only setup: venv, gpu-vendor detection (sysfs
  on linux, WMI on windows), per-vendor torch build, model download,
  `~/.local/bin` launcher, device probe
- `mcbmupscaler` / `mcbmupscaler.bat` - launchers: .venv python if
  install.py ran, else `uv run`
- `requirements.txt` - pip fallback deps; the script also carries PEP 723
  inline metadata so `uv run` resolves deps without a project file
- `models/` - gitignored, holds the safetensors weights
- `.venv/` - gitignored environment

## How it works

- Magic bytes decide zip vs extractor path vs reject; extensions can lie.
  Zip pages are read lazily from the archive in central-directory order;
  rar/7z/tar/gz are extracted to a temp dir first, then cleaned up.
- Upscale runs in tiles (TILE/MARGIN/BATCH) to bound GPU memory and
  assembles into a preallocated uint8 numpy array, so host memory stays
  bounded too. fp16 is probed with a random tensor and falls back to
  fp32 if it produces NaN. The page crosses to the device as uint8 and
  is scaled there, so the fp32 copy of the input never exists; rescue()
  rebuilds one from the uint8 array when it needs it.
- Upscaled pages are staged as files in `<output>.staging/` with a
  `manifest.jsonl` index, then zipped in one pass into a `.partial`
  file renamed on success. A crash keeps the staging dir; rerunning
  the same command resumes where it left off (`--fresh` restarts).
- The finished cbz carries a json comment (`build_output()`): entry
  count plus the `stage_head()` settings. `output_complete()` trusts
  it only when the count matches reality, so a skipped page or a
  settings change both correctly count as not finished. Outputs from
  before the comment fall back to plain entry count. `fast_complete()`
  answers the same question without opening the input at all (the
  comment pins the archive by name and size), because extraction
  formats cost a full unpack just to be skipped. The supervisor runs
  it before spawning anything, so a finished book skips in milliseconds.
- torch and spandrel import lazily through `need_torch()`: they cost
  seconds, and a skip, a dry run, `--help` or the supervisor's own
  scan should not pay that. Bare global references only resolve after
  `need_torch()` fills the module globals (module `__getattr__` does
  not fire for bare names, do not use it). The bench key avoids torch
  for the same reason; `from __future__ import annotations` keeps the
  type hints from forcing the import.
- One encode stays in flight on a single-thread pool and the next
  page's decode runs on a second thread, so neither stalls the GPU.
  PIL conversion and encoding happen inside the pool thread.
- Non-image files in the input (ComicInfo.xml etc.) pass through to the
  output unchanged. PNG pages stay lossless unless `--jpeg-png`.
- A folder input queues every archive inside in natural name order
  (`JobError` skips bad ones). The queue scan probes archives in a
  small thread pool because extractor formats unpack fully per probe.
- The main process is a supervisor and never touches the GPU.
  `supervise()` runs each input in a `--worker` subprocess (`run()`).
  MPS has returned NaN partway through long runs on pages that upscale
  cleanly in a new process, so a worker that sees non-finite output
  after good pages, or slows past 4x its best batch time, flushes its
  staged pages and exits `EXIT_RESTART`; the supervisor starts a new
  one, which resumes from staging. Non-finite on a worker's first page
  is the page itself: `rescue()` tries fp32, then cpu, then the page
  is copied as-is, and the worker restarts to drop the extra models.
  Do not keep fallback models loaded: on an 8 GB machine that swapped
  the run to a standstill.
- A worker that dies another way (exception, killed for memory) is
  restarted too, unless two in a row stage nothing new. `EXIT_RESTART`
  respawns are free while they keep staging pages and stop after 200
  fruitless ones in a row.
- The manifest head (`stage_head()`) holds file name, size, page
  count, model name and the settings that change output. A mismatch
  or an unreadable manifest is a `JobError`, never a silent wipe;
  only `--fresh` discards staged pages. `--dry-run` must not write to
  the staging dir. Skipped unreadable pages are recorded with
  `"file": null` so the manifest stays contiguous for resume.
- Ctrl-C reaches supervisor and worker; the supervisor kills a worker
  that has not exited within 5s. `--bench` is internal: a throwaway
  process runs `pick_config()`, which times every candidate device
  (each cuda gpu, xpu, mps, cpu) and sweeps batch and tile sizes on
  the winner. The probe takes minutes on slow hardware, so `--bench`
  writes the plan to a per-user cache file (`bench_cache_path()`)
  keyed by torch version, model and margin; `tune_once()` reads it
  instead of probing again, and `--reprobe` forces a re-time. Hardware
  is not in the key: a plan whose device is gone fails to load in the
  worker, which reprobes and rewrites the cache itself. The plan is
  passed to workers as `--plan` json (dev, fp16, bs, tile, sec); a
  worker without a plan probes for itself. `--bench-sec` is still
  parsed so workers spawned by an older supervisor keep working.
- Free disk space is checked against staged output before zipping and
  projected in-loop, so ENOSPC mid-run is unlikely.

## Conventions

- Python 3.9+. Stdlib plus torch, spandrel, pillow, numpy, rich. No other
  deps.
- Keep it one file: `uv run mcbmupscaler.py` depends on the PEP 723
  inline metadata, and single-file distribution is a feature. Organize
  with sections inside the file instead of splitting.
- All user-facing output goes through the rich `console`; escape dynamic
  strings with `rich.markup.escape`.
- Match the existing style: compact, type hints on signatures, docstrings
  only where behavior is non-obvious.

## Testing

- `python3 -m py_compile mcbmupscaler.py` for syntax.
- `.venv/bin/python test_mcbmupscaler.py` runs the behavior suite:
  real upscales of tiny generated books through the actual cli. A few
  minutes on a fast machine, more if the timing cache is cold. On CI
  (`CI` env set) the suite seeds the bench cache with a fixed cpu plan
  instead of paying the real probe, which can exceed the subprocess
  timeout on a shared runner.
- Real runs need the model file and a sample cbz/cbr. Verify the output
  opens in the reader.

## Writing rules (docs, comments, commit messages, CLI copy)

No AI slop. Specifically:

- No em dashes or en dashes, ever, in anything: docs, comments, commit messages, CLI output, README. Use commas, colons, or periods.
- No buzzwords or marketing adjectives: "seamless", "robust", "leverage", "elevate", "cutting-edge", "powerful", "blazing". Say what it actually does.
- No filler: "It's important to note", "In today's world", "Whether you're X or Y", "Buckle up".
- No exclamation marks.
- Short sentences. Concrete verbs. If a word adds nothing, cut it.
- Don't narrate code in comments. Explain intent only when non-obvious.
- Match the user's voice: direct, lowercase-tolerant, no fluff.

## Git

- Repo: `github.com/markoshaq/MCBMupscaler`.
- Commits happen automatically when work is done (see global rules); never push, tag, or open PRs unless explicitly asked.
- Commit messages: Conventional Commits (`<type>: imperative subject`, lowercase after the colon, ~72 chars; types feat/fix/refactor/docs/test/chore/ci/perf, no scope, body only for the why; version bumps `chore: release X.Y.Z`). No trailers, no boilerplate.
- NEVER add AI attribution: no "Generated with", "Co-Authored-By", tool or model names, or bot identities in commits, tags, PRs, or code comments.

<!-- antislop:start -->
## antislop
For UI, copy, people, mobile layout, or code comments work, read `~/.config/devin/skills/antislop/SKILL.md` (core) and then the skill for the task:
- UI / visual: `~/.config/devin/skills/antislop-ui/SKILL.md`
- Copy & text: `~/.config/devin/skills/antislop-copywriting/SKILL.md`
- People: `~/.config/devin/skills/antislop-human/SKILL.md`
- Mobile / responsive: `~/.config/devin/skills/antislop-layoutmobile/SKILL.md`
- Code comments: `~/.config/devin/skills/antislop-code/SKILL.md`
Before starting, follow the core's "Two Usage Modes" section in strict order: explicit session instruction first, then global preference, then ask. A session instruction always wins. For a resolved mode, say `antislop active: <mode> (session override).` or `antislop active: <mode> (global preference).` once before presenting findings or making edits, using the actual mode and source. Acknowledging the user's request without naming the source does not replace this notice.
Only an explicit choice of antislop during or after selects a session mode. A request to review, audit, or avoid file edits does not select a mode; read the global preference in that case. Another skill's mode does not select antislop's mode.
If the mode is unresolved, ask during/after and end the response; wait for the answer before any UI review, planning, or concept. For read-only tasks, put the active-mode notice only at the start of the final answer, never in progress messages. For editing tasks, announce before the first edit and omit it from the final answer.
To update antislop later: download `antislop.md` again, or run `npx antislop-ai --update` if it was installed as skill folders.
<!-- antislop:end -->
