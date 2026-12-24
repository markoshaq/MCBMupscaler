#!/usr/bin/env python3
"""Set up MCBMupscaler: venv, the right torch build for the gpu,
the model file, a ~/.local/bin launcher, and a device probe.

  python install.py
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
MODEL = ROOT / "models" / "4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors"
MODEL_URL = ("https://huggingface.co/easygoing0114/AI_upscalers"
             "/resolve/main/" + MODEL.name)
MODEL_SHA256 = "87badd2462ec4fe9a4d6a1e971d27cabb17540961ac588a534a7f6e0b9e135cd"
ROCM = os.environ.get("MCBMUPSCALER_ROCM", "rocm6.4")


def venv_python() -> Path:
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return VENV / exe


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def gpu_vendors() -> set:
    if sys.platform == "darwin":
        return {"apple"}
    found = set()
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=30).stdout.lower()
            for name, vendor in (("nvidia", "nvidia"), ("radeon", "amd"),
                                 ("amd", "amd"), ("intel", "intel")):
                if name in out:
                    found.add(vendor)
        except Exception:
            pass
        return found
    # linux: pci vendor ids on display-class (0x03xx) devices
    for dev in Path("/sys/bus/pci/devices").glob("*"):
        try:
            if not (dev / "class").read_text().strip().startswith("0x03"):
                continue
            v = (dev / "vendor").read_text().strip()
            found.add({"0x10de": "nvidia", "0x1002": "amd",
                       "0x8086": "intel"}.get(v, v))
        except OSError:
            continue
    return found


def torch_steps(vendors: set) -> list:
    """Extra pip steps so the right torch build lands in the venv.
    PyPI torch already carries CUDA (win/linux), MPS (mac) and XPU.
    AMD needs a nudge: ROCm wheels on linux, DirectML on windows.
    A windows box without nvidia gets directml too; it is the only
    torch path to intel/amd/arm gpus there. --upgrade because a cpu
    torch from an earlier install has to be replaced, not kept.
    spandrel imports torchvision at load time, so it must come from
    the same index as torch or the pair mismatches and crashes."""
    if "amd" in vendors and "nvidia" not in vendors:
        if os.name == "nt":
            return [["pip", "install", "--upgrade", "torch-directml"]]
        return [["pip", "install", "--upgrade", "torch", "torchvision",
                 "--index-url", f"https://download.pytorch.org/whl/{ROCM}"]]
    if os.name == "nt" and "nvidia" not in vendors:
        return [["pip", "install", "--upgrade", "torch-directml"]]
    return []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model() -> bool:
    if MODEL.exists():
        if sha256(MODEL) == MODEL_SHA256:
            return True
        print("model file is corrupt or truncated; downloading again")
        MODEL.unlink()
    MODEL.parent.mkdir(exist_ok=True)
    print(f"downloading {MODEL.name} (16 MB)")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as r, \
                open(str(MODEL) + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        if sha256(Path(str(MODEL) + ".part")) != MODEL_SHA256:
            raise OSError("checksum mismatch")
        os.replace(str(MODEL) + ".part", MODEL)
        return True
    except Exception as e:
        Path(str(MODEL) + ".part").unlink(missing_ok=True)
        print(f"model download failed ({e}); put it in models/ yourself")
        return False


def link_local():
    """~/.local/bin/mcbmupscaler as a wrapper with absolute paths."""
    if os.name == "nt":
        return
    bindir = Path.home() / ".local" / "bin"
    try:
        bindir.mkdir(parents=True, exist_ok=True)
        tgt = bindir / "mcbmupscaler"
        # the repo launcher already knows the venv-then-uv fallback
        tgt.write_text(
            "#!/bin/sh\n"
            f'exec "{ROOT / "mcbmupscaler"}" "$@"\n')
        tgt.chmod(0o755)
        if str(bindir) not in os.environ.get("PATH", "").split(os.pathsep):
            print(f"note: {bindir} is not on PATH; add it or call "
                  f"{ROOT / 'mcbmupscaler'} directly")
    except OSError:
        pass


def self_check(py: Path):
    """Run the real device probe once so the user sees what got picked.
    The probe writes the timing cache, so the first upscale reuses it."""
    if not MODEL.exists():
        print("model file missing; put it in models/ before running")
        return
    print("timing devices (a few minutes, once; the result is cached)...",
          flush=True)
    out = subprocess.run(
        [str(py), str(ROOT / "mcbmupscaler.py"), "--bench"],
        stdout=subprocess.PIPE, text=True).stdout
    try:
        plan = json.loads(out.splitlines()[-1])
        print(f"picked {plan['dev'].replace('privateuseone', 'dml')}, "
              f"fp{16 if plan['fp16'] else 32}, batch {plan['bs']}")
    except Exception:
        print("probe did not finish; it retries on the first upscale")


def main():
    if sys.version_info < (3, 9):
        sys.exit("python 3.9+ required")
    vendors = gpu_vendors()
    print(f"system: {platform.system()} {platform.machine()}, "
          f"gpu: {', '.join(sorted(vendors)) or 'none found'}")
    if not VENV.exists():
        try:
            run([sys.executable, "-m", "venv", VENV])
        except subprocess.CalledProcessError:
            sys.exit("venv failed; on debian/ubuntu install python3-venv")
    py = venv_python()
    if subprocess.run([str(py), "-m", "pip", "--version"],
                      capture_output=True).returncode:
        # venvs made by `uv` ship without pip
        if subprocess.run([str(py), "-m", "ensurepip"],
                          capture_output=True).returncode:
            print("no pip in existing .venv; recreating it")
            shutil.rmtree(VENV, ignore_errors=True)
            run([sys.executable, "-m", "venv", VENV])
    try:
        run([py, "-m", "pip", "install", "--upgrade", "pip"])
        for step in torch_steps(vendors):
            run([py, "-m"] + step)
        run([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt"])
    except subprocess.CalledProcessError:
        sys.exit("install failed; see the pip output above")
    model_ok = fetch_model()
    link_local()
    self_check(py)
    if not model_ok:
        print("\ninstall incomplete: deps are in place but the model "
              "did not download; put it in models/ and rerun install.py")
    elif os.name == "nt":
        print(f"\ndone. run:  {ROOT / 'mcbmupscaler.bat'} book.cbz")
    else:
        print(f"\ndone. run:  {ROOT / 'mcbmupscaler'} book.cbz\n"
              "or:         mcbmupscaler book.cbz "
              "(when ~/.local/bin is on PATH)")


if __name__ == "__main__":
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(__doc__)
        sys.exit(0)
    main()
