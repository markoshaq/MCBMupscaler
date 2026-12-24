#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "torch>=2.1,<3",
#   "spandrel>=0.4,<1",
#   "pillow>=10,<13",
#   "numpy>=1.26,<3",
#   "rich>=13,<15",
# ]
# ///
"""MCBMupscaler: upscale every page in a comic archive 4x with
IllustrationJaNai V3 detail.

  ./mcbmupscaler.py book.cbz
  ./mcbmupscaler.py book.cbr -o out.cbz

Output is a .cbz next to the input unless -o is given. A throwaway probe
times every device torch can see (each CUDA/ROCm gpu, Intel XPU, Apple
MPS, CPU) plus a batch and tile sweep; the winning combo is cached per
machine and the workers run it.
"""

from __future__ import annotations

import os

# MPS gets the full memory budget and falls back to CPU for ops it lacks
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # never imported at runtime here; need_torch() loads the real thing
    # when a process reaches gpu work. This block exists so annotations
    # and static analysis can see the names.
    import torch
    import torch.nn.functional as F

try:
    import numpy as np
    from PIL import Image, ImageOps
    from rich.cells import cell_len
    from rich.console import Console
    from rich.markup import escape
except ImportError:
    # ./mcbmupscaler.py uses the system python; deps live in uv's env,
    # so hand the run over when they are missing
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "run", os.path.abspath(__file__), *sys.argv[1:]]
        if os.name == "posix":
            # replace this process, so ctrl-c has no extra parent to confuse
            os.execv(uv, cmd)
        try:
            sys.exit(subprocess.call(cmd))
        except KeyboardInterrupt:
            sys.exit(130)
    raise


def need_torch():
    """torch and spandrel cost seconds to import, so they load only when
    a process reaches gpu work: a skip, a dry run, --help or the folder
    scan never pay it. Returns the spandrel loader; torch itself lands
    in the module globals, and the TYPE_CHECKING import above keeps the
    bare references visible to static analysis."""
    import importlib
    if "torch" not in globals():
        globals()["torch"] = importlib.import_module("torch")
        globals()["F"] = importlib.import_module("torch.nn.functional")
    if "_loader" not in globals():
        from spandrel import ModelLoader
        globals()["_loader"] = ModelLoader()
    return globals()["_loader"]

Image.MAX_IMAGE_PIXELS = 1_000_000_000  # real scans are big; still bounded

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
JUNK_NAMES = {".DS_Store", "Thumbs.db", "ehthumbs.db", "desktop.ini"}
ARCHIVE_SUFFIXES = {".cbz", ".cbr", ".cb7", ".cbt", ".zip", ".rar",
                    ".7z", ".tar", ".gz", ".tgz"}

MODEL_FILE = "4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors"
SEC_PER_PAGE = 33  # fallback ETA if the pre-run benchmark can't run
OUT_RATIO = 8      # 4x jpeg pages have come out near 8x the source archive

# tile edge, halo margin, tiles per batch, jpeg quality
TILE, MARGIN, BATCH, QUALITY = 256, 8, 4, 95

console = Console()

# worker exit codes the supervisor acts on
EXIT_RESTART = 75  # resume this input in a fresh process
EXIT_DISK = 28     # out of disk: stop the whole queue
EXIT_CRASH = 70    # unexpected error: retried while workers make progress
MAX_RESTARTS = 200


def size_multiple(desc) -> int:
    """Smallest dimension multiple the model accepts (8 if unspecified).

    A declared multiple_of 1 means the model takes any size; only a
    missing requirement gets the conservative fallback."""
    req = getattr(desc, "size_requirements", None)
    mult = getattr(req, "multiple_of", 0) or 0
    return mult if mult >= 1 else 8


def probe_size(desc) -> int:
    req = getattr(desc, "size_requirements", None)
    sz = max(64, getattr(req, "minimum", 0) or 0)
    return sz + (-sz) % size_multiple(desc)


def load_model(path: Path, dev: torch.device, prefer_fp16: bool):
    """Load a model, try fp16 for speed, fall back to fp32 if it produces NaNs."""
    loader = need_torch()
    desc = loader.load_from_file(str(path)).to(dev)
    desc.model.eval()

    if prefer_fp16:
        desc.model.half()
        psz = probe_size(desc)
        probe = torch.rand(1, desc.input_channels, psz, psz,
                           device=dev, dtype=torch.float16)
        try:
            with torch.inference_mode():
                out = desc.model(probe)
            if torch.isfinite(out.float()).all():
                return desc
        except Exception:
            pass
        console.print(f"[dim]fp16 unstable for {escape(path.name)}, retrying fp32[/]")
        del desc
        desc = loader.load_from_file(str(path)).to(dev)
        desc.model.eval()

    return desc


def pad_to_size(t: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    h, w = t.shape[-2:]
    ph, pw = max(0, th - h), max(0, tw - w)
    if not (ph or pw):
        return t
    # reflect only works when the pad is smaller than the axis; past that
    # it wraps visibly, so big pads get replicate instead
    if ph <= h - 1 and pw <= w - 1:
        return F.pad(t, (0, pw, 0, ph), mode="reflect")
    return F.pad(t, (0, pw, 0, ph), mode="replicate")


class Fp16Overflow(Exception):
    """Model produced NaN/inf for a page."""


class Restart(Exception):
    """Staged pages are flushed; a fresh worker should resume this input."""


def upscale_tensor(x: torch.Tensor, desc, tile: int, margin: int,
                   batch_size: int) -> np.ndarray:
    """x: 1xCxHxW float tensor in [0,1] on device. Returns a uint8 HWC
    ndarray of the full 4x raster: the frame can be many GB, so tiles are
    converted and copied to host one batch at a time instead of materializing
    a full-size tensor."""
    scale = desc.scale
    _, _, H, W = x.shape
    out = np.zeros((H * scale, W * scale, desc.output_channels), np.uint8)

    jobs = []
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            x1, y1 = min(x0 + tile, W), min(y0 + tile, H)
            fx0, fy0 = max(0, x0 - margin), max(0, y0 - margin)
            fx1, fy1 = min(W, x1 + margin), min(H, y1 + margin)
            jobs.append((fx0, fy0, fx1, fy1, x0, y0, x1, y1))

    # Tiles are padded to one spatial shape; a short last batch only adds a
    # few distinct batch sizes, which MPS caches after the first pages.
    ptile = tile + 2 * margin
    ptile += (-ptile) % size_multiple(desc)

    def drain(y, chunk):
        # one uint8 conversion + one contiguous copy per batch; the
        # isfinite reduction rides the same sync instead of stalling
        # the pipeline on its own
        finite = torch.isfinite(y).all()
        yb = (y.clamp_(0, 1).float().mul(255).round().to(torch.uint8)
              .permute(0, 2, 3, 1).cpu().numpy())
        if not bool(finite):
            raise Fp16Overflow
        for k, j in enumerate(chunk):
            fx0, fy0, _, _, x0, y0, x1, y1 = j
            oy, ox = (y0 - fy0) * scale, (x0 - fx0) * scale
            out[y0 * scale : y1 * scale, x0 * scale : x1 * scale] = \
                yb[k, oy : oy + (y1 - y0) * scale,
                   ox : ox + (x1 - x0) * scale]

    # Each forward is queued before the previous batch's copy drains, so
    # the host-side work hides under gpu compute instead of idling it.
    with torch.inference_mode():
        prev = None
        for i in range(0, len(jobs), batch_size):
            chunk = jobs[i : i + batch_size]
            batch = torch.cat(
                [pad_to_size(x[:, :, j[1] : j[3], j[0] : j[2]], ptile, ptile)
                 for j in chunk], dim=0
            )
            y = desc.model(batch)
            if prev is not None:
                drain(*prev)
            prev = (y, chunk)
        if prev is not None:
            drain(*prev)
    return out


def array_to_pil(a: np.ndarray) -> Image.Image:
    c = a.shape[2]
    if c == 1:
        return Image.fromarray(a[:, :, 0], "L")
    if c == 4:
        return Image.fromarray(a, "RGBA").convert("RGB")
    if c == 3:
        return Image.fromarray(a)
    rgb = np.zeros(a.shape[:2] + (3,), np.uint8)
    rgb[:, :, : min(3, c)] = a[:, :, : min(3, c)]
    return Image.fromarray(rgb)


def encode_page(img: Image.Image, name: str, quality: int = QUALITY,
                jpeg_png: bool = False) -> tuple[str, bytes]:
    # png keeps its lossless form unless --jpeg-png; everything else becomes
    # jpg because every reader handles it
    buf = io.BytesIO()
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".png" and not jpeg_png:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(buf, "PNG")
        return name, buf.getvalue()
    out_name = name if ext in (".jpg", ".jpeg") \
        else str(PurePosixPath(name).with_suffix(".jpg"))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, "JPEG", quality=quality, subsampling=0)
    return out_name, buf.getvalue()


def device(choice: str = "auto") -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "mps":
        if not torch.backends.mps.is_available():
            die("mps requested but not available")
        return torch.device("mps")
    if choice == "cuda":
        if not torch.cuda.is_available():
            die("cuda requested but not available")
        return torch.device("cuda")
    if choice == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            die("xpu requested but not available")
        return torch.device("xpu")
    if choice == "dml":
        dml = _dml()
        if dml is None or not dml.device_count():
            die("dml requested but torch-directml is not installed")
        return dml.device(0)
    devs = candidate_devices()
    return devs[0] if devs else torch.device("cpu")


def _dml():
    """torch_directml module, or None. Optional dep: it is the only
    torch backend that reaches AMD/Intel/ARM gpus on Windows."""
    try:
        import torch_directml
        return torch_directml
    except ImportError:
        return None


def candidate_devices() -> list:
    """Every accelerator torch can see: each NVIDIA/ROCm gpu, each Intel
    gpu, Apple Silicon, any DirectML gpu. CPU is left out; callers add
    it themselves. A broken driver must not kill the scan, so each
    backend fails on its own."""
    devs = []
    try:
        if torch.cuda.is_available():
            devs += [torch.device("cuda", i)
                     for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    xpu = getattr(torch, "xpu", None)
    try:
        if xpu is not None and xpu.is_available():
            devs += [torch.device("xpu", i) for i in range(xpu.device_count())]
    except Exception:
        pass
    try:
        if torch.backends.mps.is_available():
            devs.append(torch.device("mps"))
    except Exception:
        pass
    try:
        dml = _dml()
        if dml is not None:
            devs += [dml.device(i) for i in range(dml.device_count())]
    except Exception:
        pass
    return devs


def dev_label(dev) -> str:
    # torch-directml devices show up as "privateuseone:N"; print dml:N
    return str(dev).replace("privateuseone", "dml")


def dev_sync(dev, y=None):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()
    elif y is not None:
        y.reshape(-1)[0].item()  # directml runs lazily; force a readback


def dev_clear(dev):
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "xpu":
        torch.xpu.empty_cache()


def probe_devices(choice: str) -> list:
    """Devices worth timing for a choice. Auto means all of them; cpu
    joins unless a cuda or mps gpu is present (a cpu pass takes minutes
    and never beats those anyway; xpu/dml igpus can lose to cpu)."""
    if choice != "auto":
        return [device(choice)]
    devs = candidate_devices()
    if not any(d.type in ("cuda", "mps") for d in devs):
        devs.append(torch.device("cpu"))
    return devs


def batch_candidates(dev) -> list:
    # mps shares memory with the OS, so big batches swap for minutes
    # instead of erroring; cpu is already thread-parallel inside the op
    if dev.type in ("cpu", "mps"):
        return [1, 2, 4]
    return [1, 2, 4, 8, 16]


def probe_one(model_path, dev, margin):
    """(sec per batch, desc) for a device that can really run the model:
    pad, forward, uint8 and the readback all have to work, not just a
    forward pass. On a raise the function's locals die with it, so a
    half-loaded model never survives a failed probe."""
    desc = load_model(model_path, dev, prefer_fp16=dev.type != "cpu")
    dt = next(desc.model.parameters()).dtype
    upscale_tensor(torch.rand(1, desc.input_channels, 64, 64,
                             device=dev, dtype=dt),
                   desc, 64, margin, 1)
    return benchmark(desc, dev, margin, BATCH), desc


def pick_config(model_path, devs, margin):
    """Time the model on each device, then sweep batch and tile sizes
    on the winner. Returns (device, desc, batch, tile, sec per call).
    All rates compare sec per unit of tile area."""
    best_sec, best_dev, best_desc = None, None, None
    for dev in devs:
        # stderr so the --bench stdout stays pure json for the supervisor;
        # a probe is minutes on slow hardware and needs a sign of life
        print(f"timing {dev_label(dev)}...", file=sys.stderr, flush=True)
        try:
            sec, desc = probe_one(model_path, dev, margin)
        except Exception:
            print(f"{dev_label(dev)}: cannot run the model, skipping",
                  file=sys.stderr, flush=True)
            dev_clear(dev)
            continue
        if best_desc is not None and sec >= best_sec:
            del desc
            dev_clear(dev)
            continue
        if best_desc is not None:
            best_desc = None  # drop before the clear frees its blocks
            dev_clear(best_dev)
        best_sec, best_dev, best_desc = sec, dev, desc
    if best_desc is None:
        raise JobError("no device could run the model")
    sec, dev, desc = best_sec, best_dev, best_desc
    best_rate, best_t, bsz, bst = \
        sec / (BATCH * TILE * TILE), sec, BATCH, TILE
    for cand in batch_candidates(dev):
        if cand == BATCH:
            continue
        try:
            t = benchmark(desc, dev, margin, cand)
        except Exception:
            if cand > bsz:
                break  # a heavier batch only asks for more memory
            continue
        if t / (cand * TILE * TILE) < best_rate:
            best_rate, best_t, bsz = t / (cand * TILE * TILE), t, cand
    for cand in (384, 512):
        try:
            t = benchmark(desc, dev, margin, bsz, cand)
        except Exception:
            break  # a bigger tile only asks for more memory
        if t / (bsz * cand * cand) < best_rate:
            best_rate, best_t, bst = t / (bsz * cand * cand), t, cand
    return dev, desc, bsz, bst, best_t


def natkey(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def parse_pages(spec: str):
    """'10-20' or '7' -> (lo, hi), 1-based inclusive page range."""
    if "-" in spec:
        a, _, b = spec.partition("-")
        lo = int(a) if a else 1
        hi = int(b) if b else 10**9
    else:
        lo = hi = int(spec)
    if lo < 1 or hi < lo:
        raise ValueError
    return lo, hi


def extract_cmd(tool: str, exe: str, tmp: str, src: str,
                password: str = None) -> list:
    if tool == "unar":
        cmd = [exe, "-quiet", "-f", "-o", tmp, "-D", src]
        if password:
            cmd += ["-password", password]
        return cmd
    if tool in ("unrar", "rar"):
        cmd = [exe, "x", "-o+", "-idq", "-y"]
        if password:
            cmd.append(f"-p{password}")
        return cmd + [src, tmp + os.sep]
    if tool in ("7z", "7zz", "7za"):
        cmd = [exe, "x", f"-o{tmp}", "-y", "-bso0", "-bsp0"]
        if password:
            cmd.append(f"-p{password}")
        return cmd + [src]
    if tool == "bsdtar":
        cmd = [exe, "-xf", src, "-C", tmp]
        if password:
            cmd += ["--passphrase", password]
        return cmd
    return [exe, "-xf", src, "-C", tmp]  # tar: no password support


def extract_archive(src: str, tmp: str, password: str = None):
    """Extract a rar/7z/tar/gz archive into tmp via external extractors."""
    tools = ("unar", "unrar", "rar", "7z", "7zz", "7za", "bsdtar", "tar")
    for tool in tools:
        exe = shutil.which(tool)
        if not exe:
            continue
        try:
            ok = subprocess.run(extract_cmd(tool, exe, tmp, src, password),
                                capture_output=True,
                                stdin=subprocess.DEVNULL, timeout=1800).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            return
        for p in Path(tmp).iterdir():  # clear partial files before next tool
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
    why = "wrong password?" if password else "encrypted? try --password"
    raise JobError(
        f"could not extract archive with {', '.join(tools[:-1])}, or tar ({why})")


def arcname(name: str) -> str:
    """Normalize an in-archive name to forward slashes."""
    return name.replace("\\", "/")


def is_junk(name: str) -> bool:
    """OS cruft that can ride along in archives."""
    p = PurePosixPath(name)
    return p.name in JUNK_NAMES or p.name.startswith("._") or "__MACOSX" in p.parts


def is_safe(name: str) -> bool:
    """Reject names that would escape the archive root when unzipped."""
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts


def collect_extracted_pages(tmp: str):
    """(page list, passthrough files) after extraction.

    Extraction loses the archive's stored order, so natkey is the stable
    fallback here; zip input keeps central-directory order instead."""
    root = Path(tmp)
    kids = [p for p in root.iterdir()]
    if (len(kids) == 1 and kids[0].is_dir() and not kids[0].is_symlink()
            and kids[0].name != "__MACOSX"):
        root = kids[0]  # extractor made a containing dir
    # os.walk instead of rglob: pathlib followed directory symlinks
    # before 3.13, which let an archive reach files outside tmp
    found = []
    for dirpath, _dirs, files in os.walk(root, followlinks=False):
        for fn in files:
            p = Path(dirpath) / fn
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            if is_junk(rel):
                continue
            found.append((rel, p))
    pages, extra = [], []
    for rel, p in sorted(found, key=lambda t: natkey(t[0])):
        (pages if p.suffix.lower() in IMG_EXTS else extra).append((rel, p))
    return pages, extra


def die(msg: str, code: int = 1):
    console.print(f"[red]{escape(msg)}[/]")
    sys.exit(code)


class JobError(Exception):
    """One input failed; a folder run reports it and moves to the next."""


def completion_meta(dst) -> dict:
    """The completion record a finished cbz carries in its comment,
    or {} when missing or unreadable. The entry count is checked so a
    truncated copy, a half-written file or a re-zipped book does not
    pass with stale metadata."""
    try:
        with zipfile.ZipFile(dst) as zf:
            meta = json.loads(zf.comment)
            if (isinstance(meta, dict) and meta.get("mu") == 1
                    and meta.get("entries") == len(zf.infolist())):
                return meta
    except Exception:
        pass
    return {}


def output_complete(dst: str, want: int, head: dict) -> bool:
    """True when dst already holds a finished cbz for this source.

    A finished zip carries its settings in the comment: entry counts
    alone cannot tell a skipped page from a missing one, and cannot
    tell a quality-95 output from the quality-80 rerun asked for.
    Outputs written before the comment existed fall back to the count."""
    try:
        meta = completion_meta(dst)
        if meta:
            return all(meta.get(k) == v for k, v in head.items())
        with zipfile.ZipFile(dst) as zf:
            return len(zf.infolist()) == want
    except Exception:
        return False


def settings_head(src, model_path, args) -> dict:
    """The run identity that is knowable without opening the archive."""
    return {"src": Path(src).name, "size": Path(src).stat().st_size,
            "model": Path(model_path).name, "quality": args.quality,
            "pages": args.pages, "margin": args.margin,
            "jpeg_png": args.jpeg_png}


def fast_complete(dst, src, model_path, args) -> bool:
    """Completion check that never opens the input: the comment pins
    the archive by name and size and the settings match, so the output
    must have come from this exact run. Extraction formats cost a full
    unpack just to count their pages, so skipping without one matters."""
    if args.fresh or not Path(dst).exists() \
            or Path(str(dst) + ".staging").exists():
        return False
    meta = completion_meta(dst)
    if not meta:
        return False
    try:
        head = settings_head(src, model_path, args)
    except OSError:
        return False
    return all(meta.get(k) == v for k, v in head.items())


def report_skip(src, pos=None):
    prefix = f"[{pos}] " if pos else ""
    console.print(f"[dim]{prefix}skip {escape(Path(src).name)}: "
                  "output already complete[/]")


def out_path(src, args) -> str:
    dst = args.output or str(Path(src).with_name(f"{Path(src).stem}.4x.cbz"))
    suffix = Path(dst).suffix.lower()
    if suffix not in (".cbz", ".zip"):
        dst = str(Path(dst).with_suffix(".cbz")) if suffix else dst + ".cbz"
    return dst


def open_input(src, args):
    """Magic-byte dispatch: zip handle or temp extraction.
    Returns (zin, tmp, raw_pages, extra, read_page); caller owns cleanup."""
    with open(src, "rb") as fh:
        head = fh.read(512)
    is_zip = head[:2] == b"PK"
    is_pdf = head[:4] == b"%PDF"
    extracted = (not is_zip and not is_pdf and
                 (head.startswith(b"Rar!") or head[:6] == b"7z\xbc\xaf\x27\x1c"
                  or head[257:262] == b"ustar" or head[:2] == b"\x1f\x8b"))
    if is_pdf:
        raise JobError("pdf upscaling is not supported")
    if not (is_zip or extracted):
        raise JobError("unrecognized file format")

    pwd = args.password.encode() if args.password else None
    if extracted:
        tmp = tempfile.mkdtemp(prefix="mcbmupscaler-")
        try:
            extract_archive(src, tmp, args.password)
            raw_pages, extra = collect_extracted_pages(tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return None, tmp, raw_pages, extra, lambda p: Path(p).read_bytes()

    try:
        zin = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise JobError("not a valid zip/cbz")
    raw_pages, extra = [], []
    try:
        for info in zin.infolist():
            nm = arcname(info.filename)
            if info.is_dir() or not is_safe(nm) or is_junk(nm):
                continue
            (raw_pages if PurePosixPath(nm).suffix.lower() in IMG_EXTS else extra) \
                .append((nm, info))
        # infolist() is central-directory order, which is the archive's
        # stored page order; --pages indexes into it
        read_page = lambda i: zin.read(i, pwd=pwd)
    except BaseException:
        zin.close()
        raise
    return zin, None, raw_pages, extra, read_page


def close_input(zin, tmp):
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    if zin is not None:
        zin.close()


def stage_head(src, n: int, model_path, args) -> dict:
    """What a staging dir must match before its pages are reused."""
    return {**settings_head(src, model_path, args), "n": n}


def staged_pages(stage_dir: Path, want: dict):
    """(reusable pages, settings that differ) from a staging manifest.

    Names are compared without their folder, so moving the book or this
    repo keeps the progress. A missing manifest counts as no progress;
    an unreadable one raises, since staged pages may sit beside it and
    a guess must never discard them."""
    # manifests written before these keys existed ran with the defaults
    old = {"pages": None, "margin": MARGIN, "jpeg_png": False}
    try:
        lines = (stage_dir / "manifest.jsonl").read_text().splitlines()
    except OSError:
        return [], []
    if not lines:
        return [], []
    try:
        head = json.loads(lines[0])
        for k in ("src", "model"):
            head[k] = Path(head[k]).name
    except Exception:
        raise JobError("staged manifest is unreadable; "
                       "use --fresh to discard it")
    diff = [k for k, v in want.items() if head.get(k, old.get(k)) != v]
    if diff:
        return [], diff
    kept = []
    for ln in lines[1:]:
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            break
        # file is None for a page that was skipped as unreadable
        if not isinstance(e, dict) or e.get("i") != len(kept) or (
                e.get("file") and not (stage_dir / e["file"]).exists()):
            break
        kept.append(e)
    return kept, []


def staged_count(src, args) -> int:
    """Staged page entries for an input: how the supervisor sees progress.
    The manifest's first line is the settings head, not a page."""
    try:
        manifest = Path(out_path(src, args) + ".staging") / "manifest.jsonl"
        return max(0, len(manifest.read_text().splitlines()) - 1)
    except OSError:
        return 0


def fmt_eta(sec: float) -> str:
    if sec < 90:
        return f"~{round(sec)}s"
    h, m = divmod(round(sec / 60), 60)
    return f"~{h}h {m:02d}m" if h else f"~{m}m"


def fmt_clock(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def progress_line(done: int, w: int, n: int, name: str, iw: int, ih: int,
                  scale: int, dt: float, elapsed: float, eta: float):
    """One terminal line per page: position, name, sizes left-aligned,
    timing right-aligned. A name too long for the terminal gets
    middle-truncated so the timing column never wraps."""
    dims = f"{iw}x{ih} -> {iw * scale}x{ih * scale}"
    took = f"{dt:>6.1f}s"
    clock = (f"  elapsed {fmt_clock(elapsed):>8}  eta {fmt_clock(eta):>8}")
    right = took + clock
    left = f"{done:>{w}}/{n}  {name}  {dims}"
    gap = console.width - cell_len(left) - cell_len(right)
    if gap < 2:
        keep = max(4, console.width - cell_len(right)
                   - cell_len(f"{done:>{w}}/{n}    {dims}") - 3)
        if cell_len(name) > keep:
            name = name[: keep // 2] + "…" + name[-(keep - keep // 2):]
        left = f"{done:>{w}}/{n}  {name}  {dims}"
        gap = console.width - cell_len(left) - cell_len(right)
        if gap < 1:
            # even the fixed parts overflow a narrow terminal; the page
            # dimensions are the first thing to go
            left = f"{done:>{w}}/{n}  {name}"
            gap = max(1, console.width - cell_len(left) - cell_len(right))
    console.print(f"[dim]{escape(left)}[/]{' ' * gap}"
                  f"[green]{took}[/][dim]{clock}[/]")


def tile_count(wh, tile: int = TILE) -> int:
    w, h = wh
    return ((w + tile - 1) // tile) * ((h + tile - 1) // tile)


def tile_calls(wh, batch: int = BATCH, tile: int = TILE) -> int:
    """Batched model calls needed for one page at its real size."""
    return (tile_count(wh, tile) + batch - 1) // batch


def sniff_pages(pages, extracted: bool, zin, pwd=None) -> list:
    """(w, h) per page from headers only; failures get the median page."""
    raw = []
    for _, ref in pages:
        try:
            if extracted:
                with Image.open(ref) as im:
                    raw.append(im.size)
            else:
                with zin.open(ref, pwd=pwd) as fh, \
                        Image.open(io.BytesIO(fh.read(262144))) as im:
                    raw.append(im.size)
        except Exception:
            raw.append(None)
    known = sorted((s for s in raw if s and s[0] * s[1]),
                   key=lambda s: s[0] * s[1])
    med = known[len(known) // 2] if known else (1200, 1700)
    return [s if s and s[0] * s[1] else med for s in raw]


def benchmark(desc, dev: torch.device, margin: int = MARGIN,
              batch: int = BATCH, tile: int = TILE) -> float:
    """Seconds per tile batch on this machine; the warmup pass pre-compiles."""
    dtype = next(desc.model.parameters()).dtype
    ptile = tile + 2 * margin
    ptile += (-ptile) % size_multiple(desc)
    x = torch.rand(batch, desc.input_channels, ptile, ptile,
                   device=dev, dtype=dtype)
    with torch.inference_mode():
        dev_sync(dev, desc.model(x))
        ts = []
        for _ in range(2):
            t = time.monotonic()
            dev_sync(dev, desc.model(x))
            ts.append(time.monotonic() - t)
            # same-shape dense compute barely varies between passes, and
            # on a slow device the second pass costs real probe time
            if ts[0] > 2.0:
                break
    del x
    dev_clear(dev)
    return sum(ts) / len(ts)


def main():
    p = argparse.ArgumentParser(
        prog="mcbmupscaler",
        description="MCBMupscaler: upscale every page in a comic archive "
                    "(4x IllustrationJaNai V3 detail)")
    p.add_argument("input", nargs="?",
                   help="input archive or folder of archives "
                        "(.cbz/.zip/.cbr/.rar/.cb7/.7z/.cbt/.tar/.gz/.tgz)")
    p.add_argument("-o", "--output", help="output .cbz path")
    p.add_argument("--model", help="model file (default: the IllustrationJaNai "
                                   "V3 detail model in models/)")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda", "xpu", "dml"],
                   default="auto",
                   help="compute device (default: auto, times all of them)")
    p.add_argument("--quality", type=int, default=QUALITY, metavar="N",
                   help="jpeg quality 1-100 (default 95)")
    p.add_argument("--margin", type=int, default=MARGIN, metavar="N",
                   help="tile context margin in px (default 8)")
    p.add_argument("--pages", metavar="A-B",
                   help="only upscale pages A-B (1-based; applies to each input)")
    p.add_argument("--password", help="password for encrypted archives")
    p.add_argument("--jpeg-png", action="store_true",
                   help="encode .png pages as jpeg too (default keeps png lossless)")
    p.add_argument("--quiet", action="store_true", help="hide per-page progress")
    p.add_argument("--dry-run", action="store_true",
                   help="show what would happen and exit")
    p.add_argument("--fresh", action="store_true",
                   help="ignore staged progress and restart")
    p.add_argument("--reprobe", action="store_true",
                   help="re-time the devices instead of using the cached result")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--bench", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--plan", help=argparse.SUPPRESS)
    # an older supervisor may still pass this; accepted and ignored
    p.add_argument("--bench-sec", type=float, help=argparse.SUPPRESS)
    # some launchers hand the path over with a '-/' or '-~' prefix
    argv = [a[1:] if a.startswith(("-/", "-~")) else a for a in sys.argv[1:]]
    args, rest = p.parse_known_args(argv)
    if rest:
        if len(rest) == 1 and not args.input:
            args.input = rest[0]  # e.g. a file whose name starts with '-'
        else:
            p.error(f"unrecognized arguments: {' '.join(rest)}")

    if not 1 <= args.quality <= 100:
        p.error("--quality must be 1-100")
    if args.margin < 0:
        p.error("--margin must be >= 0")
    if args.pages:
        try:
            parse_pages(args.pages)
        except ValueError:
            p.error("--pages expects A-B or N (1-based)")
    model_path = Path(args.model).expanduser() if args.model \
        else MODEL_DIR / MODEL_FILE
    if args.bench:
        key = bench_key(model_path, args)
        plan = None if args.reprobe else load_bench_cache(key)
        if plan is None:
            need_torch()
            dev, desc, bsz, bst, sec = pick_config(
                model_path, probe_devices(args.device), args.margin)
            plan = {"dev": str(dev), "bs": bsz, "tile": bst, "sec": sec,
                    "fp16": next(desc.model.parameters()).dtype == torch.float16}
            save_bench_cache(key, plan)
        print(json.dumps(plan))
        return

    src = args.input
    if not src:
        p.error("input file required")
    if not args.worker:  # typed paths get cleaned up; worker paths are exact
        src = os.path.expanduser(src.strip().strip("'\""))
        if not Path(src).exists() and Path(src.lstrip("-")).exists():
            src = src.lstrip("-")
    elif not args.password:
        args.password = os.environ.get("MCBMUPSCALER_PWD")
    if not Path(src).exists():
        die(f"no such file: {src}")

    if os.path.isdir(src):
        if args.output:
            p.error("--output does not apply to folder input")
        try:
            files = sorted(
                (f for f in Path(src).iterdir() if f.is_file()
                 and f.suffix.lower() in ARCHIVE_SUFFIXES
                 and not f.name.endswith(".4x.cbz")),
                key=lambda f: natkey(f.name))
        except OSError as e:
            die(f"cannot read folder: {e}")
        if not files:
            die(f"no archives in folder: {src}")
    else:
        files = [src]

    def attempt(f, pos=None):
        # pos is the "k/n" queue position string, only set in folder runs
        prefix = f"[{pos}] " if pos else ""
        try:
            run(f, args, pos)
            return 0
        except Restart:
            raise
        except JobError as e:
            console.print(f"[red]{prefix}{escape(Path(f).name)}: "
                          f"{escape(str(e))}[/]")
        except Exception as e:
            console.print(f"[red]{prefix}{escape(Path(f).name)}: "
                          f"{escape(type(e).__name__ + ': ' + str(e))}[/]")
            return EXIT_CRASH
        return 1

    if args.worker:
        try:
            sys.exit(attempt(src, os.environ.get("MCBMUPSCALER_QUEUE")))
        except Restart:
            sys.exit(EXIT_RESTART)

    # which inputs are already finished is knowable from the output zips
    # alone; a fully finished run never spawns the bench process at all
    done_fast = {}
    if not args.dry_run:
        for f in files:
            done_fast[f] = fast_complete(out_path(f, args), f,
                                         model_path, args)
    # finished inputs skip without the model file; only real work needs it
    todo = not args.dry_run and not all(done_fast.values())
    if todo and not model_path.exists():
        die(f"missing model: {model_path}")
    plan = tune_once(args, model_path) if todo else None
    if len(files) > 1 and (args.dry_run or todo):
        queue_eta(files, args, model_path, plan)
    if (todo and sys.platform == "darwin"
            and shutil.which("caffeinate")):
        # an unattended queue should not lose the night to idle sleep
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])

    # The gpu work happens in worker processes, never here: a worker that
    # sees non-finite output exits and a new one resumes from staging.
    failed = []
    multi = len(files) > 1
    for k, f in enumerate(files, 1):
        pos = f"{k}/{len(files)}" if multi else None
        # a finished book skips in milliseconds; spawning a worker just
        # to print the skip costs seconds of torch import. Skips list
        # densely; the blank lines are for books that do work.
        if not args.dry_run and done_fast.get(f):
            report_skip(f, pos)
            continue
        if multi:
            console.print()
        rc = attempt(f, pos) if args.dry_run else supervise(f, args, plan, pos)
        if rc == EXIT_DISK:
            sys.exit(1)
        if rc:
            failed.append(f)
    if failed:
        if multi:
            names = ", ".join(escape(Path(f).name) for f in failed[:8])
            more = f" and {len(failed) - 8} more" if len(failed) > 8 else ""
            console.print(f"\n[yellow]{len(failed)}/{len(files)} "
                          f"files failed: {names}{more}[/]")
        sys.exit(1)


def worker_flags(args) -> list:
    flags = [f"--device={args.device}", f"--quality={args.quality}",
             f"--margin={args.margin}"]
    for opt in ("output", "model", "pages"):
        if getattr(args, opt):
            flags.append(f"--{opt}={getattr(args, opt)}")
    if args.jpeg_png:
        flags.append("--jpeg-png")
    if args.quiet:
        flags.append("--quiet")
    if args.reprobe:
        # matters only in the --bench subprocess; a worker never reads
        # the cache either way
        flags.append("--reprobe")
    return flags


def bench_cache_path() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME")
                    or Path.home() / ".cache")
    return root / "mcbmupscaler" / "bench.json"


def bench_key(model_path, args) -> str:
    """What a cached probe result depends on: torch build, the model file
    and the settings that change the timing. Computed without importing
    torch, so fast paths stay fast. Hardware is deliberately not part of
    it: a device that vanishes makes the worker's plan fail to load, the
    worker reprobes and rewrites the cache, while a device that arrives
    only means a still-valid plan until the next --reprobe."""
    try:
        import importlib.metadata
        tver = importlib.metadata.version("torch")
    except Exception:
        tver = "?"
    try:
        size = model_path.stat().st_size
    except OSError:
        size = 0
    return json.dumps({
        "torch": tver, "choice": args.device,
        "model": model_path.name, "model_size": size,
        "margin": args.margin}, sort_keys=True)


def load_bench_cache(key: str):
    try:
        return json.loads(bench_cache_path().read_text()).get(key)
    except Exception:
        return None


def save_bench_cache(key: str, plan: dict):
    """Best effort like the probe itself; an unwritable cache dir just
    means the next run probes again."""
    try:
        path = bench_cache_path()
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {}
        data[key] = plan
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)
    except Exception:
        pass


def tune_once(args, model_path):
    """Fastest device/dtype/batch for this machine. Probing takes minutes
    on slow hardware, so the result is cached in the user cache dir and
    only recomputed when torch, the model or the margin changes.
    None if the probe fails; workers then probe for themselves."""
    if not args.reprobe:
        cached = load_bench_cache(bench_key(model_path, args))
        if cached:
            return cached
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--bench",
         *worker_flags(args)], stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True)
    try:
        # minutes of silence on slow hardware, so spin while it runs
        with console.status("[dim]timing devices to find the fastest "
                            "(once; the result is cached)[/]"):
            out, _ = proc.communicate()
    except KeyboardInterrupt:
        # without this the probe keeps running gpu work as an orphan
        proc.kill()
        proc.wait()
        raise
    try:
        return json.loads(out.splitlines()[-1])
    except (IndexError, ValueError):
        return None


def supervise(src, args, plan, pos=None) -> int:
    """Run one input in worker processes until it is done; returns the
    last worker's exit code."""
    base = [sys.executable, os.path.abspath(__file__), "--worker",
            *worker_flags(args)]
    if plan:
        base.append("--plan=" + json.dumps(plan))
    fresh = args.fresh
    strikes = 0
    restarts = 0
    # a password on the command line sits in the process list for hours;
    # the worker picks it up from the environment instead, along with
    # the queue position it prints in its header
    env = dict(os.environ)
    if args.password:
        env["MCBMUPSCALER_PWD"] = args.password
    if pos:
        env["MCBMUPSCALER_QUEUE"] = pos
    while restarts < MAX_RESTARTS:
        before = staged_count(src, args)
        proc = subprocess.Popen(
            base + (["--fresh"] if fresh else []) + ["--", str(src)],
            env=env)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            # the worker got the same ctrl-c. Finished pages are already
            # staged, so a worker stuck in a long model call is killed
            # rather than left holding gpu memory.
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        if rc in (130, -2):
            raise KeyboardInterrupt
        grew = staged_count(src, args) > before
        if rc == EXIT_CRASH or rc < 0:
            # a gpu error or a kill for memory is worth another worker,
            # but two in a row without a new page is a real failure
            strikes = 0 if grew else strikes + 1
            if strikes == 2:
                return rc
            console.print("[yellow]worker stopped unexpectedly; "
                          "restarting it[/]")
        elif rc == EXIT_RESTART:
            # a planned restart costs a torch import and a model load,
            # so only one that staged nothing new counts against the cap
            restarts = 0 if grew else restarts + 1
        else:
            return rc
        fresh = False  # a restart must keep what the last worker staged
    console.print(f"[red]{escape(Path(src).name)}: gave up after "
                  f"{MAX_RESTARTS} fruitless restarts[/]")
    return 1


def build_output(dst: str, stage_dir: Path, staged: list, extra: list,
                 extracted: bool, zin, pwd, head: dict, data_bytes: int):
    """Assemble the final cbz from the staged pages in one pass.

    Pages are ZIP_STORED: they are already jpeg or png, deflate only
    slows readers down. The zip comment records the run settings, so
    output_complete() can tell a finished book from a lookalike even
    when some pages never made it in as files. Written to a .partial
    file and renamed, so a crash never leaves a truncated cbz."""
    free_b = shutil.disk_usage(Path(dst).parent).free
    if free_b < data_bytes:
        die(f"not enough disk for output "
            f"({data_bytes / 1e9:.1f} GB staged)", EXIT_DISK)
    tmp_dst = dst + ".partial"
    seen = set()
    renamed = []

    def unique(nm):
        # two pages or extras can share a name; later copies get a ~
        orig = nm
        while nm in seen:
            pp = PurePosixPath(nm)
            nm = str(pp.with_name(pp.stem + "~" + pp.suffix))
        seen.add(nm)
        if nm != orig:
            renamed.append(f"{orig}->{nm}")
        return nm

    try:
        with zipfile.ZipFile(tmp_dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, ref in extra:
                arc = unique(name)
                if extracted:
                    zout.write(str(ref), arc)
                else:
                    with zin.open(ref, pwd=pwd) as sf, \
                            zout.open(arc, "w") as df:
                        shutil.copyfileobj(sf, df, 1024 * 1024)
            written = 0
            for e in staged:
                # an unreadable page is recorded with no file and does
                # not exist in the output either; the comment's entry
                # count is what proves nothing else is missing
                if not e["file"]:
                    continue
                zout.write(str(stage_dir / e["file"]), unique(e["arc"]),
                           compress_type=zipfile.ZIP_STORED)
                written += 1
            entries = len(extra) + written
            zout.comment = json.dumps(
                {"mu": 1, "entries": entries, **head}).encode()
        os.replace(tmp_dst, dst)
    except BaseException:
        Path(tmp_dst).unlink(missing_ok=True)
        raise
    if renamed:
        console.print(f"[dim]renamed duplicate entries: "
                      f"{escape(', '.join(renamed))}[/]")


def run(src, args, pos=None):
    tmp = None
    zin = None

    def bail(msg):
        # drop whatever this input opened, then let the queue skip it
        close_input(zin, tmp)
        raise JobError(msg)

    model_path = Path(args.model).expanduser() if args.model else MODEL_DIR / MODEL_FILE

    dst = out_path(src, args)
    if Path(dst).resolve() == Path(src).resolve():
        bail("output path is the input file")
    if not Path(dst).parent.exists():
        bail(f"output directory does not exist: {Path(dst).parent}")

    stage_dir = Path(str(dst) + ".staging")

    # proven complete without even opening the input; extraction formats
    # cost a full unpack otherwise
    if fast_complete(dst, src, model_path, args):
        report_skip(src, pos)
        return

    pwd = args.password.encode() if args.password else None

    zin, tmp, raw_pages, extra, read_page = open_input(src, args)
    extracted = tmp is not None

    page_range = parse_pages(args.pages) if args.pages else None
    pages = raw_pages
    if page_range:
        lo, hi = page_range
        pages = pages[lo - 1:hi]
    n = len(pages)
    if not n:
        bail("no images found in input")

    head = stage_head(src, n, model_path, args)

    # the full check: outputs written before completion metadata existed
    # only match on entry count
    if (Path(dst).exists() and not stage_dir.exists() and not args.fresh
            and output_complete(dst, len(extra) + n, head)):
        report_skip(src, pos)
        close_input(zin, tmp)
        return

    prefix = f"[dim][{pos}][/] " if pos else ""
    console.print(f"{prefix}[bold]{escape(Path(src).name)}[/] -> "
                  f"[cyan]4x detail[/] -> {escape(Path(dst).name)}")
    free_gb = shutil.disk_usage(Path(dst).parent).free / 1e9
    if free_gb < Path(src).stat().st_size / 1e9 * OUT_RATIO:
        console.print(f"[yellow]warning: only {free_gb:.0f} GB free "
                      f"on {escape(str(Path(dst).parent))}[/]")

    # Staged output: pages land as files in dst.staging while the cbz is
    # assembled at the end, so a crash leaves resumable progress behind.
    manifest_path = stage_dir / "manifest.jsonl"
    try:
        manifest_pages, diff = staged_pages(stage_dir, head) \
            if stage_dir.exists() and not args.fresh else ([], [])
    except JobError as e:
        bail(str(e))
    if diff:
        # hours of pages may sit in there: never discard them on a guess
        what = ", ".join("page count" if k == "n" else k for k in diff)
        bail(f"staged progress was made with a different {what}; "
             "rerun with the old settings or use --fresh to discard it")
    start_idx = len(manifest_pages)
    if start_idx:
        console.print(f"[dim]resuming {start_idx}/{n} pages[/]")

    # only the pages still to do get sniffed; staged ones are already paid for
    sizes = {i: s for i, s in enumerate(
        sniff_pages(pages[start_idx:], extracted, zin, pwd), start_idx)}
    staged_bytes = sum((stage_dir / e["file"]).stat().st_size
                       for e in manifest_pages if e["file"])

    px_left = sum(w * h for w, h in sizes.values())

    if args.dry_run:  # returns before anything on disk is touched
        left = n - start_idx
        eta = ""
        # a cached timing makes the estimate free; probing for a dry
        # run would defeat the point, so a miss means no estimate
        plan = load_bench_cache(bench_key(model_path, args))
        if plan:
            sec = sum(tile_calls(s, plan["bs"], plan.get("tile", TILE))
                      for s in sizes.values()) * plan["sec"]
            eta = f", {fmt_eta(sec)} estimated"
        console.print(f"[dim]dry run: {left} page{'s' if left != 1 else ''} "
                      f"to go, output {escape(dst)}{eta}[/]")
        if not model_path.exists():
            console.print(f"[yellow]warning: model file missing: "
                          f"{escape(str(model_path))}[/]")
        close_input(zin, tmp)
        return

    if stage_dir.exists() and not manifest_pages:
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(exist_ok=True)
    with open(manifest_path, "w") as f:
        f.write(json.dumps(head) + "\n")
        for e in manifest_pages:
            f.write(json.dumps(e) + "\n")

    if not model_path.exists():
        bail(f"missing model: {model_path}")

    # The supervisor's probe plan wins; without one (probe failed, an old
    # supervisor passed --bench-sec, worker run by hand) the worker times
    # the candidates itself. Everything before this point ran torch-free,
    # so a skipped or bailing input never pays the import.
    need_torch()
    desc, dev, bsz, bst, bench = None, None, BATCH, TILE, -1.0
    if args.plan:
        try:
            plan = json.loads(args.plan)
            dev = torch.device(plan["dev"])
            if dev.type == "privateuseone":
                _dml()  # import registers the backend
            desc = load_model(model_path, dev, bool(plan["fp16"]))
            bsz, bench = int(plan["bs"]), float(plan["sec"])
            bst = int(plan.get("tile", TILE))
        except Exception:
            desc = None
    if desc is None:
        dev, desc, bsz, bst, bench = pick_config(
            model_path, probe_devices(args.device), args.margin)
        # a probe is a probe whoever runs it: the next run skips it
        save_bench_cache(bench_key(model_path, args), {
            "dev": str(dev), "bs": bsz, "tile": bst, "sec": bench,
            "fp16": next(desc.model.parameters()).dtype == torch.float16})
    is_fp16 = next(desc.model.parameters()).dtype == torch.float16
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    est = sum(tile_calls(s, bsz, bst) for s in sizes.values()) * bench
    console.print(f"[dim]{n} page{'s' if n != 1 else ''} on {dev_label(dev)}, "
                  f"fp{16 if is_fp16 else 32}, batch {bsz}, tile {bst}[/]")
    # the blank line separates the plan from the progress lines; quiet
    # mode has none, so it skips straight to the one before Done
    console.print(f"[dim]{fmt_eta(est)} estimated[/]"
                  + ("\n" if not args.quiet else ""))
    t0 = time.monotonic()
    done = start_idx
    w = len(str(n))

    pool = ThreadPoolExecutor(1)
    prep = ThreadPoolExecutor(1)
    pending = []
    samples = deque(maxlen=12)  # per-page timings for the eta window
    prep_map = {}

    def prepare(i):
        name, ref = pages[i]
        try:
            data = read_page(ref)
        except Exception:
            return None, None, "read"
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img)
            if "A" in img.getbands() or "transparency" in img.info:
                img = Image.alpha_composite(
                    Image.new("RGBA", img.size, (255, 255, 255, 255)),
                    img.convert("RGBA")).convert("RGB")
            else:
                img = img.convert("RGB")
            return None, img, None
        except Exception:
            return data, None, "decode"

    def store(i, name, arr):
        # PIL conversion and jpeg encode run here on the pool thread so the
        # GPU pipeline is never stalled by host-side work
        out_name, out_data = encode_page(array_to_pil(arr), name,
                                         args.quality, args.jpeg_png)
        staged = f"{i:05d}{PurePosixPath(out_name).suffix}"
        (stage_dir / staged).write_bytes(out_data)
        return out_name, staged

    def store_raw(i, name, data):
        staged = f"{i:05d}{PurePosixPath(name).suffix}"
        (stage_dir / staged).write_bytes(data)
        return name, staged

    def manifest_add(i, arc, staged):
        nonlocal staged_bytes
        if staged:
            staged_bytes += (stage_dir / staged).stat().st_size
        e = {"i": i, "arc": arc, "file": staged}
        manifest_pages.append(e)
        with open(manifest_path, "a") as f:
            f.write(json.dumps(e) + "\n")

    def drain(keep=1):
        while len(pending) > keep:
            f, pi = pending.pop(0)
            arc, staged = f.result()
            manifest_add(pi, arc, staged)

    def trim():
        dev_clear(dev)

    def rescue(name, arr):
        """fp16 overflowed on a clean device, so the page itself is the
        trigger: fp32 on the device, then cpu. Small batches keep the
        fp32 activations inside the memory the fp16 path was using."""
        tries = [(dev, 2)] if is_fp16 else []
        if dev.type != "cpu":
            tries.append((torch.device("cpu"), 1))
        if not tries:
            return None  # already fp32 on cpu: nothing left to retry with
        arr32 = arr.astype(np.float32) / 255.0
        base = torch.from_numpy(arr32).permute(2, 0, 1).unsqueeze(0)
        for d, batch in tries:
            console.print(f"[yellow]non-finite output on {escape(name)}; "
                          f"retrying fp32 on {d.type}[/]")
            trim()
            try:
                desc = load_model(model_path, d, prefer_fp16=False)
                return upscale_tensor(base.to(d), desc, TILE, args.margin, batch)
            except Exception:
                # Fp16Overflow, but also OOM or a driver fault: the next
                # fallback is smaller and on a different device
                pass
        return None

    clean_pages = 0  # pages this process has upscaled without trouble
    best_tile = float("inf")

    # Pages are staged as files, then zipped in one pass at the end. A
    # crash or cancel keeps dst.staging so rerunning resumes where it left off.
    try:
        if start_idx < n:
            prep_map[start_idx] = prep.submit(prepare, start_idx)
        for i in range(start_idx, n):
            t_iter = time.monotonic()
            name, ref = pages[i]
            data, img, err = prep_map.pop(i).result()
            if i + 1 < n:
                prep_map[i + 1] = prep.submit(prepare, i + 1)
            px_left -= sizes[i][0] * sizes[i][1]

            if err == "read":
                done += 1
                # a warning, not progress: even --quiet shows it
                console.print(
                    f"[yellow]{done:>{w}}/{n}  unreadable page "
                    f"{escape(name)}, skipping[/]")
                # recorded without a file, so a resume does not stop here
                drain(0)
                manifest_add(i, name, None)
                continue
            if img is None:
                done += 1
                console.print(
                    f"[yellow]{done:>{w}}/{n}  unreadable page "
                    f"{escape(name)}, copying as-is[/]")
                pending.append((pool.submit(store_raw, i, name, data), i))
                drain()
                continue

            # the page crosses to the device as uint8: a quarter of the
            # bytes of fp32, and the fp32 copy of the input never exists.
            # np.array copies: PIL buffers are read-only and torch
            # warns about them even though nothing writes here
            arr = np.array(img)
            x = (torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                 .to(dev).to(torch.float16 if is_fp16 else torch.float32)
                 .mul_(1 / 255))

            t1 = time.monotonic()
            rescued = False
            try:
                res = upscale_tensor(x, desc, bst, args.margin, bsz)
            except Fp16Overflow:
                if clean_pages:
                    # After good pages this is device state, not the page:
                    # the same page comes out clean in a new process.
                    drain(0)
                    console.print(
                        f"[yellow]{dev_label(dev)} output went non-finite on "
                        f"{escape(name)}; restarting the worker[/]")
                    raise Restart
                rescued = True
                res = rescue(name, arr)
            if res is None:
                # nothing produced a finite page; ship it at source size
                # rather than lose the volume
                done += 1
                console.print(
                    f"[yellow]{done:>{w}}/{n}  {escape(name)} failed "
                    "to upscale, copying as-is[/]")
                pending.append(
                    (pool.submit(store_raw, i, name, read_page(ref)), i))
                drain(0)
                if i + 1 < n:
                    raise Restart
                continue
            dt = time.monotonic() - t1
            scale = desc.scale
            pending.append((pool.submit(store, i, name, res), i))
            # at most one encode stays in flight: it overlaps the next
            # page's upscale without hoarding tensors
            drain()

            done += 1
            clean_pages += not rescued
            del x, arr, res
            trim()
            if done % 16 == 0:
                free_b = shutil.disk_usage(Path(dst).parent).free
                if free_b < staged_bytes / done * (n - done) * 1.2:
                    drain(0)
                    die("not enough disk for projected output", EXIT_DISK)
            elapsed = time.monotonic() - t0
            samples.append((img.width * img.height, time.monotonic() - t_iter))
            rate = sum(d for _, d in samples) / sum(p for p, _ in samples)
            eta = max(0.0, rate * px_left)
            if not args.quiet:
                progress_line(done, w, n, name, img.width, img.height,
                              scale, dt, elapsed, eta)
            if rescued and i + 1 < n:
                # drop the fallback models with the process
                drain(0)
                raise Restart
            per_tile = dt / tile_count((img.width, img.height), bst)
            best_tile = min(best_tile, per_tile)
            if clean_pages >= 3 and per_tile > 4 * best_tile and i + 1 < n:
                # a worker that slows this much is swapping, not working
                drain(0)
                console.print(f"[yellow]{dev_label(dev)} slowed to "
                              f"{per_tile / best_tile:.0f}x; "
                              "restarting the worker[/]")
                raise Restart

        drain(0)

        staged = [e for e in manifest_pages if e["file"]]
        if not staged:
            raise JobError("no readable pages (encrypted archive? try --password)")
        build_output(dst, stage_dir, staged, extra, extracted, zin, pwd,
                     head, staged_bytes)
        shutil.rmtree(stage_dir, ignore_errors=True)
    except KeyboardInterrupt:
        drain(0)  # the encode in flight is a finished page; record it
        raise
    finally:
        prep.shutdown(wait=True)
        pool.shutdown(wait=True)
        close_input(zin, tmp)

    size_mb = Path(dst).stat().st_size / 1e6
    mb = f"{size_mb:.1f}" if size_mb < 10 else f"{size_mb:.0f}"
    took = time.monotonic() - t0
    took = f"{took:.0f}s" if took < 90 else fmt_clock(took)
    console.print(f"\n[bold green]Done[/]  {escape(dst)}  "
                  f"({took}, {n} page{'s' if n != 1 else ''}, {mb} MB)")


def scan_input(src, args, model_path, batch: int = BATCH, tile: int = TILE):
    """Remaining model work for one input, for the folder ETA.
    Returns (tile calls, pages left, already done)."""
    if fast_complete(out_path(src, args), src, model_path, args):
        return 0, 0, True
    zin, tmp, raw_pages, extra, _ = open_input(src, args)
    try:
        dst = out_path(src, args)
        stage_dir = Path(str(dst) + ".staging")
        page_range = parse_pages(args.pages) if args.pages else None
        pages = raw_pages[page_range[0] - 1:page_range[1]] \
            if page_range else raw_pages
        n = len(pages)
        if not n:
            raise JobError("no images found in input")
        head = stage_head(src, n, model_path, args)
        if (Path(dst).exists() and not stage_dir.exists() and not args.fresh
                and output_complete(dst, len(extra) + n, head)):
            return 0, 0, True
        kept, diff = staged_pages(stage_dir, head) \
            if stage_dir.exists() and not args.fresh else ([], [])
        if diff:
            raise JobError("staged progress has other settings")
        start_idx = len(kept)
        pwd = args.password.encode() if args.password else None
        sizes = sniff_pages(pages[start_idx:], tmp is not None, zin, pwd)
        return sum(tile_calls(s, batch, tile)
                   for s in sizes), n - start_idx, False
    finally:
        close_input(zin, tmp)


def queue_eta(files, args, model_path, plan):
    """One-line ETA for a whole folder run; best effort, never fatal.
    Non-zip archives have to be extracted to count their pages, so the
    scan runs a few probes in parallel."""
    def scan(f):
        try:
            return f, scan_input(f, args, model_path,
                            plan["bs"] if plan else BATCH,
                            plan.get("tile", TILE) if plan else TILE)
        except Exception:
            return f, (0, 0, False)

    try:
        console.print(f"[dim]scanning {len(files)} archives...[/]")
        total, todo, src_bytes = 0.0, 0, 0
        with ThreadPoolExecutor(min(4, len(files))) as scans:
            for f, (calls, left, _) in scans.map(scan, files):
                if left:
                    todo += 1
                    src_bytes += Path(f).stat().st_size
                    total += calls * plan["sec"] if plan else left * SEC_PER_PAGE
        if total > 0:
            console.print(f"[dim]queue estimate: {fmt_eta(total)} "
                          f"for {todo} file{'s' if todo != 1 else ''}[/]")
        need = src_bytes * OUT_RATIO
        free_b = shutil.disk_usage(Path(files[0]).parent).free
        if need > free_b:
            console.print(
                f"[yellow]warning: roughly {need / 1e9:.0f} GB of output "
                f"expected, {free_b / 1e9:.0f} GB free[/]")
    except KeyboardInterrupt:
        raise
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        if "--worker" not in sys.argv:  # the supervisor reports it once
            console.print("\n[dim]Cancelled[/]")
        sys.exit(130)
