#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "torch",
#   "spandrel>=0.4",
#   "pillow>=10",
#   "numpy",
#   "rich",
# ]
# ///
"""Upscale every page in a .cbz/.cbr with 4x IllustrationJaNai V3 detail.

  ./mangaupscale.py book.cbz
  ./mangaupscale.py -filepath book.cbr -o out.cbz

Output is a .cbz next to the input unless -o is given.
Uses CUDA, Apple Silicon (MPS), or CPU, whichever is available.
"""

import os

# MPS gets the full memory budget and falls back to CPU for ops it lacks
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import io
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from spandrel import ModelLoader
from rich.cells import cell_len
from rich.console import Console
from rich.markup import escape

Image.MAX_IMAGE_PIXELS = 1_000_000_000  # real scans are big; still bounded

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
JUNK_NAMES = {".DS_Store", "Thumbs.db", "ehthumbs.db", "desktop.ini"}

MODEL_FILE = "4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors"
SEC_PER_PAGE = 33  # rough estimate on this machine

# tile edge, halo margin, tiles per batch, jpeg quality
TILE, MARGIN, BATCH, QUALITY = 256, 0, 4, 95

console = Console()
_loader = ModelLoader()


def size_multiple(desc) -> int:
    """Smallest dimension multiple the model accepts (8 if unspecified)."""
    req = getattr(desc, "size_requirements", None)
    mult = getattr(req, "multiple_of", 0) or 0
    return mult if mult > 1 else 8


def probe_size(desc) -> int:
    req = getattr(desc, "size_requirements", None)
    sz = max(64, getattr(req, "minimum", 0) or 0)
    return sz + (-sz) % size_multiple(desc)


def load_model(path: Path, dev: torch.device, prefer_fp16: bool):
    """Load a model, try fp16 for speed, fall back to fp32 if it produces NaNs."""
    desc = _loader.load_from_file(str(path)).to(dev)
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
        console.log(f"[yellow]fp16 unstable for {escape(path.name)}, retrying fp32[/]")
        del desc
        desc = _loader.load_from_file(str(path)).to(dev)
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


def upscale_tensor(x: torch.Tensor, desc, tile: int, margin: int, batch_size: int) -> torch.Tensor:
    """x: 1xCxHxW float tensor in [0,1] on device. Returns upscaled tensor."""
    scale = desc.scale
    _, _, H, W = x.shape
    out = torch.zeros(1, desc.output_channels, H * scale, W * scale,
                      device=x.device, dtype=x.dtype)

    jobs = []
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            x1, y1 = min(x0 + tile, W), min(y0 + tile, H)
            fx0, fy0 = max(0, x0 - margin), max(0, y0 - margin)
            fx1, fy1 = min(W, x1 + margin), min(H, y1 + margin)
            jobs.append((fx0, fy0, fx1, fy1, x0, y0, x1, y1))

    # Every batch is padded to one fixed shape, so MPS compiles a single
    # graph per page instead of a new one for each edge-tile shape.
    ptile = tile + 2 * margin
    ptile += (-ptile) % size_multiple(desc)

    with torch.inference_mode():
        for i in range(0, len(jobs), batch_size):
            chunk = jobs[i : i + batch_size]
            real = len(chunk)
            # Pad the last chunk to a full batch so its shape never differs.
            chunk += [chunk[-1]] * (batch_size - real)
            batch = torch.cat(
                [pad_to_size(x[:, :, j[1] : j[3], j[0] : j[2]], ptile, ptile)
                 for j in chunk], dim=0
            )
            y = desc.model(batch).clamp_(0, 1)
            for k, j in enumerate(chunk[:real]):
                fx0, fy0, _, _, x0, y0, x1, y1 = j
                oy, ox = (y0 - fy0) * scale, (x0 - fx0) * scale
                out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = y[
                    k : k + 1, :, oy : oy + (y1 - y0) * scale, ox : ox + (x1 - x0) * scale
                ]
    return out


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    # fp16 overflow can leak nan/inf into the array; clip keeps pixels sane
    a = t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
    a = np.nan_to_num(a, nan=0.0, posinf=255.0, neginf=0.0)
    a = a.clip(0, 255).round().astype(np.uint8)
    c = a.shape[2]
    if c == 4:
        return Image.fromarray(a, "RGBA").convert("RGB")
    if c < 3:
        return Image.fromarray(a[:, :, 0], "L")
    return Image.fromarray(a[:, :, :3])


def encode_page(img: Image.Image, name: str) -> tuple[str, bytes]:
    # png keeps its lossless form; everything else becomes jpg because
    # every reader handles it
    buf = io.BytesIO()
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".png":
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(buf, "PNG")
        return name, buf.getvalue()
    out_name = name if ext in (".jpg", ".jpeg") else str(PurePosixPath(name).with_suffix(".jpg"))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, "JPEG", quality=QUALITY, subsampling=0)
    return out_name, buf.getvalue()


def device() -> torch.device:
    if torch.cuda.is_available():  # NVIDIA or AMD ROCm (both expose as cuda)
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def natkey(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def rar_cmd(tool: str, exe: str, tmp: str, src: str) -> list:
    if tool == "unar":
        return [exe, "-quiet", "-f", "-o", tmp, "-D", src]
    if tool in ("unrar", "rar"):
        return [exe, "x", "-o+", "-idq", "-y", src, tmp + os.sep]
    if tool == "7z":
        return [exe, "x", f"-o{tmp}", "-y", "-bso0", "-bsp0", src]
    return [exe, "-xf", src, "-C", tmp]  # bsdtar or tar (libarchive reads rar)


def extract_rar(src: str, tmp: str):
    """Extract a rar archive into tmp; needs unar, unrar, 7-Zip, or bsdtar."""
    for tool in ("unar", "unrar", "rar", "7z", "bsdtar", "tar"):
        exe = shutil.which(tool)
        if not exe:
            continue
        try:
            ok = subprocess.run(rar_cmd(tool, exe, tmp, src), capture_output=True,
                                stdin=subprocess.DEVNULL, timeout=1800).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            return
        for p in Path(tmp).iterdir():  # clear partial files before next tool
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    die("could not extract rar archive (install unar, unrar, or 7-Zip)")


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


def collect_rar_pages(tmp: str):
    """(page list, passthrough files) after extraction, natural-sorted."""
    root = Path(tmp)
    kids = [p for p in root.iterdir()]
    if len(kids) == 1 and kids[0].is_dir() and kids[0].name != "__MACOSX":
        root = kids[0]  # extractor made a containing dir
    pages, extra = [], []
    for p in sorted(root.rglob("*"), key=lambda p: natkey(str(p.relative_to(root)))):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if is_junk(rel):
            continue
        (pages if p.suffix.lower() in IMG_EXTS else extra).append((rel, p))
    return pages, extra


def die(msg: str):
    console.print(f"[red]{escape(msg)}[/]")
    sys.exit(1)


def fmt_eta(sec: float) -> str:
    return f"~{round(sec / 60)}m" if sec >= 90 else f"~{round(sec)}s"


def fmt_clock(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def main():
    p = argparse.ArgumentParser(
        prog="mangaupscale",
        description="Upscale every page in a .cbz/.cbr (4x IllustrationJaNai V3 detail)")
    p.add_argument("input", nargs="?", help="input .cbz or .cbr")
    p.add_argument("-filepath", "--filepath", help="input .cbz or .cbr")
    p.add_argument("-o", "--output", help="output .cbz path")
    # some launchers hand the path over with a '-/' or '-~' prefix
    argv = [a[1:] if a.startswith(("-/", "-~")) else a for a in sys.argv[1:]]
    args, rest = p.parse_known_args(argv)
    if rest:
        if len(rest) == 1 and not (args.input or args.filepath):
            args.input = rest[0]  # e.g. a file whose name starts with '-'
        else:
            p.error(f"unrecognized arguments: {' '.join(rest)}")

    if args.filepath and args.input:
        p.error("input given twice (positional and -filepath)")
    src = args.filepath or args.input
    if not src:
        p.error("input file required (positional or -filepath)")
    src = os.path.expanduser(src.strip().strip("'\""))
    if not Path(src).exists() and Path(src.lstrip("-")).exists():
        src = src.lstrip("-")
    if not Path(src).exists():
        die(f"no such file: {src}")
    if Path(src).suffix.lower() not in (".cbz", ".cbr"):
        die(f"expected a .cbz or .cbr, got: {src}")

    # Sniff magic bytes; extensions can lie (a zip named .cbr, a rar named .cbz).
    with open(src, "rb") as fh:
        magic = fh.read(8)
    is_rar = magic.startswith(b"Rar!")
    if not (is_rar or magic[:2] == b"PK"):
        die(f"not a zip or rar archive: {src}")

    model_path = MODEL_DIR / MODEL_FILE
    if not model_path.exists():
        die(f"missing model: {model_path}")

    dst = args.output or str(Path(src).with_name(f"{Path(src).stem}.4x.cbz"))
    suffix = Path(dst).suffix.lower()
    if suffix not in (".cbz", ".zip"):
        dst = str(Path(dst).with_suffix(".cbz")) if suffix else dst + ".cbz"
    if Path(dst).resolve() == Path(src).resolve():
        die("output path is the input file")
    if not Path(dst).parent.exists():
        die(f"output directory does not exist: {Path(dst).parent}")

    dev = device()
    prefer_fp16 = dev.type in ("cuda", "mps")  # fp16 on CPU is slower than fp32
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    tmp = None
    zin = None
    if is_rar:
        tmp = tempfile.mkdtemp(prefix="mangaupscale-")
        try:
            extract_rar(src, tmp)
            raw_pages, extra = collect_rar_pages(tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        read_page = read_extra = lambda p: Path(p).read_bytes()
    else:
        try:
            zin = zipfile.ZipFile(src)
        except zipfile.BadZipFile:
            die(f"not a valid zip/cbz: {src}")
        raw_pages, extra = [], []
        for info in zin.infolist():
            nm = arcname(info.filename)
            if info.is_dir() or not is_safe(nm) or is_junk(nm):
                continue
            (raw_pages if PurePosixPath(nm).suffix.lower() in IMG_EXTS else extra) \
                .append((nm, info))
        raw_pages.sort(key=lambda kv: natkey(kv[0]))
        read_page = read_extra = lambda i: zin.read(i)

    pages = raw_pages
    n = len(pages)
    if not n:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        die("no images found in input")

    est = SEC_PER_PAGE * n
    console.print(
        f"\n[bold]{escape(Path(src).name)}[/] -> [cyan]4x detail[/] -> {escape(Path(dst).name)}")
    console.print(
        f"[dim]{n} pages on {dev.type}, {fmt_eta(SEC_PER_PAGE)}/page expected, "
        f"{fmt_eta(est)} total[/]\n")

    model_desc = load_model(model_path, dev, prefer_fp16)
    t0 = time.monotonic()
    done = 0
    w = len(str(n))

    # Write to a side file, rename at the end. A crash or cancel can never
    # leave a truncated archive masquerading as the finished output.
    tmp_dst = dst + ".partial"
    try:
        with zipfile.ZipFile(tmp_dst, "w", zipfile.ZIP_DEFLATED) as zout:
            seen = set()

            def unique(nm):
                while nm in seen:
                    pp = PurePosixPath(nm)
                    nm = str(pp.with_name(pp.stem + "~" + pp.suffix))
                seen.add(nm)
                return nm

            for name, ref in extra:
                zout.writestr(unique(name), read_extra(ref))

            wlock = threading.Lock()
            pool = ThreadPoolExecutor(1)
            pending = []

            def store(img, name):
                out_name, out_data = encode_page(img, name)
                with wlock:
                    zout.writestr(unique(out_name), out_data,
                                  compress_type=zipfile.ZIP_STORED)

            def store_raw(name, data):
                with wlock:
                    zout.writestr(unique(name), data,
                                  compress_type=zipfile.ZIP_STORED)

            try:
                for name, ref in pages:
                    data = read_page(ref)
                    try:
                        img = Image.open(io.BytesIO(data))
                        img = ImageOps.exif_transpose(img)
                        if "A" in img.getbands() or "transparency" in img.info:
                            img = Image.alpha_composite(
                                Image.new("RGBA", img.size, (255, 255, 255, 255)),
                                img.convert("RGBA")).convert("RGB")
                        else:
                            img = img.convert("RGB")
                    except Exception:
                        done += 1
                        console.print(
                            f"[yellow]{done:>{w}}/{n}  unreadable page "
                            f"{escape(name)}, copying as-is[/]")
                        pending.append(pool.submit(store_raw, name, data))
                        while len(pending) > 1:
                            pending.pop(0).result()
                        continue

                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    x32 = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
                    x = x32.half() if next(model_desc.model.parameters()).dtype == torch.float16 \
                        else x32

                    t1 = time.monotonic()
                    y = upscale_tensor(x, model_desc, TILE, MARGIN, BATCH)
                    if not torch.isfinite(y).all():
                        console.print(
                            f"[yellow]fp16 overflow on {escape(name)}; retrying fp32[/]")
                        model_desc = load_model(model_path, dev, prefer_fp16=False)
                        y = upscale_tensor(x32, model_desc, TILE, MARGIN, BATCH)
                    dt = time.monotonic() - t1
                    scale = model_desc.scale
                    pending.append(pool.submit(store, tensor_to_pil(y), name))
                    del y
                    # at most one encode stays in flight: the zip write
                    # overlaps the next decode without hoarding tensors
                    while len(pending) > 1:
                        pending.pop(0).result()

                    if dev.type == "mps":
                        torch.mps.empty_cache()
                    elif dev.type == "cuda":
                        torch.cuda.empty_cache()
                    done += 1
                    elapsed = time.monotonic() - t0
                    eta = elapsed / done * (n - done)
                    left = (f"{done:>{w}}/{n}  {name}  {img.width}x{img.height} -> "
                            f"{img.width * scale}x{img.height * scale}")
                    right = (f"{dt:>6.1f}s  elapsed {fmt_clock(elapsed):>8}  "
                             f"eta {fmt_clock(eta):>8}")
                    gap = console.width - cell_len(left) - cell_len(right)
                    if gap < 2:  # name too long for this terminal: middle-truncate it
                        keep = max(4, console.width - cell_len(right) - cell_len(
                            f"{done:>{w}}/{n}    {img.width}x{img.height} -> "
                            f"{img.width * scale}x{img.height * scale}") - 3)
                        if cell_len(name) > keep:
                            name = name[: keep // 2] + "…" + name[-(keep - keep // 2):]
                        left = (f"{done:>{w}}/{n}  {name}  {img.width}x{img.height} -> "
                                f"{img.width * scale}x{img.height * scale}")
                        gap = max(1, console.width - cell_len(left) - cell_len(right))
                    console.print(
                        f"[dim]{escape(left)}[/]{' ' * gap}"
                        f"[green]{right[:7]}[/][dim]{right[7:]}[/]")
                for f in pending:
                    f.result()
            finally:
                pool.shutdown(wait=True)
        os.replace(tmp_dst, dst)
    except BaseException:
        Path(tmp_dst).unlink(missing_ok=True)
        raise
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        if zin is not None:
            zin.close()

    size_mb = Path(dst).stat().st_size / 1e6
    console.print(f"\n[bold green]Done[/]  {escape(dst)}  "
                  f"({time.monotonic() - t0:.0f}s, {n} pages, {size_mb:.0f} MB)")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Cancelled[/]")
        sys.exit(130)
