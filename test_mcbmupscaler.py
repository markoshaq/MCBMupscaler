#!/usr/bin/env python3
"""Behavior tests: real upscales on tiny generated books.

  .venv/bin/python test_mcbmupscaler.py

Everything runs through the real cli. Pages are tiny so a suite pass
takes minutes, not hours; the device probe is paid once per machine
(the timing cache covers it after the first run of anything).
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "mcbmupscaler.py"
PY = sys.executable

passed, failed = [], []


def check(ok, label):
    (passed if ok else failed).append(label)
    print(f"{'PASS' if ok else 'FAIL'}: {label}")


def page_bytes(w, h, fmt="JPEG"):
    img = Image.effect_noise((32, 32), 64).convert("RGB").resize((w, h))
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def make_cbz(path, pages, xml=True, junk=False):
    """pages: list of (name, bytes or None); None writes corrupt bytes."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in pages:
            z.writestr(name, data if data is not None else b"not an image")
        if xml:
            z.writestr("ComicInfo.xml", "<ComicInfo><Title>T</Title></ComicInfo>")
        if junk:
            z.writestr(".DS_Store", "junk")
            z.writestr("thumbs/._page01.jpg", "junk")


def jpg(w=160, h=240):
    return page_bytes(w, h, "JPEG")


def png(w=160, h=240):
    return page_bytes(w, h, "PNG")


def run_cli(args, cwd, timeout=600):
    return subprocess.run([PY, str(CLI), *args], cwd=cwd,
                          capture_output=True, text=True, timeout=timeout)


def run_worker(book, cwd, plan, extra=(), timeout=600):
    return run_cli(["--worker", "--quiet", f"--plan={json.dumps(plan)}",
                    *extra, "--", book], cwd, timeout)


def seed_bench_cache():
    """CI runners are shared cpu boxes where the real probe can run past
    the subprocess timeout. The suite only needs a working plan, not the
    fastest one, so hand --bench and tune_once() a fixed cpu plan through
    the same cache file the probe writes."""
    sys.path.insert(0, str(ROOT))
    import mcbmupscaler as mc
    args = types.SimpleNamespace(device="auto", margin=mc.MARGIN)
    mc.save_bench_cache(
        mc.bench_key(mc.MODEL_DIR / mc.MODEL_FILE, args),
        {"dev": "cpu", "bs": 1, "tile": mc.TILE, "sec": 1.0,
         "fp16": False})


def get_plan(cwd):
    if os.environ.get("CI"):
        seed_bench_cache()
    out = run_cli(["--bench"], cwd)
    if out.returncode != 0 or not out.stdout.strip():
        print(out.stderr[-4000:])
        raise SystemExit("bench probe failed")
    return json.loads(out.stdout.splitlines()[-1])


def entries(path):
    with zipfile.ZipFile(path) as z:
        return sorted(i.filename for i in z.infolist())


def comment(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.comment)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mcbmupscaler-test-"))
    os.chdir(tmp)
    print(f"test dir: {tmp}")
    plan = get_plan(tmp)
    print(f"plan: {plan['dev']} batch {plan['bs']} tile {plan['tile']}")

    def cli_args(extra=()):
        return ["--quiet", *extra]

    # --- basic upscale, content correctness
    make_cbz("basic.cbz", [("page01.jpg", jpg()), ("page02.jpg", jpg()),
                           ("page03.png", png())], xml=True, junk=True)
    r = run_worker("basic.cbz", tmp, plan)
    out = tmp / "basic.4x.cbz"
    check(r.returncode == 0 and out.exists(), "basic: worker completes")
    got = entries(out)
    check(got == ["ComicInfo.xml", "page01.jpg", "page02.jpg", "page03.png"],
          "basic: entries keep names, junk filtered")
    with zipfile.ZipFile(out) as z:
        im = Image.open(io.BytesIO(z.read("page01.jpg")))
        check(im.size == (640, 960), "basic: page upscaled 4x")
        im = Image.open(io.BytesIO(z.read("page03.png")))
        check(im.format == "PNG" and im.size == (640, 960),
              "basic: png stays png")
        check(z.read("ComicInfo.xml").startswith(b"<ComicInfo>"),
              "basic: xml passes through")
    meta = comment(out)
    check(meta.get("mu") == 1 and meta.get("entries") == 4
          and meta.get("n") == 3, "basic: completion metadata written")
    check(not (tmp / "basic.4x.cbz.staging").exists(), "basic: staging cleaned")

    # --- rerun skips without reprocessing
    r = run_worker("basic.cbz", tmp, plan)
    check("already complete" in r.stdout + r.stderr, "skip: rerun skips")

    # --- strictness: settings change means not complete
    make_cbz("q.cbz", [("page01.jpg", jpg())], xml=False)
    run_worker("q.cbz", tmp, plan)
    run_worker("q.cbz", tmp, plan, extra=["--quality", "80"])
    check(comment(tmp / "q.4x.cbz").get("quality") == 80,
          "strict: quality change reprocesses")

    # --- corrupt page is copied as-is, book still completes
    make_cbz("bad.cbz", [("page01.jpg", jpg()), ("page02.jpg", None)], xml=False)
    r = run_worker("bad.cbz", tmp, plan)
    check(r.returncode == 0, "corrupt: book completes")
    with zipfile.ZipFile(tmp / "bad.4x.cbz") as z:
        check(z.read("page02.jpg") == b"not an image",
              "corrupt: page copied as-is")

    # --- interrupted run resumes
    make_cbz("big.cbz", [(f"page{i:02d}.jpg", jpg()) for i in range(1, 5)],
             xml=False)
    proc = subprocess.Popen(
        [PY, str(CLI), "--worker", "--quiet",
         f"--plan={json.dumps(plan)}", "--", "big.cbz"],
        cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    manifest = tmp / "big.4x.cbz.staging" / "manifest.jsonl"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if manifest.exists() and len(manifest.read_text().splitlines()) > 1:
            break
        time.sleep(0.5)
    proc.kill()
    proc.wait()
    staged = len(manifest.read_text().splitlines()) - 1 if manifest.exists() else 0
    check(staged >= 1, f"resume: pages staged before kill ({staged})")
    r = run_worker("big.cbz", tmp, plan)
    check(r.returncode == 0 and len(entries(tmp / "big.4x.cbz")) == 4,
          "resume: finishes all pages")

    # --- staging with other settings is never discarded silently
    (tmp / "big.4x.cbz").unlink()
    proc = subprocess.Popen(
        [PY, str(CLI), "--worker", "--quiet",
         f"--plan={json.dumps(plan)}", "--", "big.cbz"],
        cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if manifest.exists() and len(manifest.read_text().splitlines()) > 1:
            break
        time.sleep(0.5)
    proc.kill()
    proc.wait()
    r = run_worker("big.cbz", tmp, plan, extra=["--margin", "16"])
    check("different" in r.stdout + r.stderr and "--fresh" in r.stdout + r.stderr,
          "mismatch: bails with a --fresh hint")
    check(manifest.exists(), "mismatch: staged pages kept")

    # --- an unreadable manifest bails instead of discarding staged pages
    manifest.write_text("not json\n")
    r = run_worker("big.cbz", tmp, plan)
    out = r.stdout + r.stderr
    check(r.returncode != 0 and "unreadable" in out and "--fresh" in out,
          "corrupt-manifest: bails with a --fresh hint")
    check(manifest.exists(), "corrupt-manifest: staged pages kept")

    # --- dry run writes nothing
    make_cbz("dry.cbz", [("page01.jpg", jpg())], xml=False)
    r = run_cli(["dry.cbz", "--dry-run"], tmp)
    check("dry run" in r.stdout + r.stderr
          and not (tmp / "dry.4x.cbz.staging").exists()
          and not (tmp / "dry.4x.cbz").exists(),
          "dry-run: plan printed, nothing written")

    # --- full pipeline through the supervisor
    make_cbz("sup.cbz", [("page01.jpg", jpg())], xml=False)
    r = run_cli(["sup.cbz"], tmp)
    check(r.returncode == 0 and (tmp / "sup.4x.cbz").exists(),
          "supervisor: plain run completes")

    # --- folder mode: bad file reported, good ones finish
    folder = tmp / "queue"
    folder.mkdir()
    make_cbz(folder / "aa.cbz", [("page01.jpg", jpg())], xml=False)
    (folder / "broken.cbz").write_bytes(b"this is not an archive")
    r = run_cli(["queue"], tmp, timeout=600)
    out = r.stdout + r.stderr
    check((folder / "aa.4x.cbz").exists(), "folder: good archive done")
    check("broken.cbz" in out, "folder: bad file reported")
    check(r.returncode != 0, "folder: exit code reflects the failure")
    r = run_cli(["queue"], tmp, timeout=300)
    check("already complete" in r.stdout + r.stderr,
          "folder: rerun skips finished output")

    # --- tar input via the system extractor
    if shutil.which("tar"):
        import tarfile
        with tarfile.open("t.cbt", "w") as t:
            data = jpg()
            info = tarfile.TarInfo("page01.jpg")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        r = run_worker("t.cbt", tmp, plan)
        check(r.returncode == 0 and len(entries(tmp / "t.4x.cbz")) == 1,
              "tar: cbt input upscales")

        # a symlinked dir in the archive must not reach outside tmp
        if os.name == "posix":
            outside = tmp / "outside"
            outside.mkdir()
            (outside / "secret.txt").write_text("do not leak")
            with tarfile.open("evil.cbt", "w") as t:
                info = tarfile.TarInfo("link")
                info.type = tarfile.SYMTYPE
                info.linkname = str(outside)
                t.addfile(info)
                data = jpg()
                info = tarfile.TarInfo("page01.jpg")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            r = run_worker("evil.cbt", tmp, plan)
            got = entries(tmp / "evil.4x.cbz") if r.returncode == 0 else []
            check(r.returncode == 0 and got == ["page01.jpg"],
                  "tar: archive symlinks cannot escape the extraction dir")
    else:
        print("SKIP: tar not on PATH")

    # --- encrypted 7z through the full supervisor path
    sevenz = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")
    if sevenz:
        (tmp / "page01.jpg").write_bytes(jpg())
        subprocess.run([sevenz, "a", "-ptestpw", "enc.cb7", "page01.jpg"],
                       cwd=tmp, capture_output=True, check=True)
        (tmp / "page01.jpg").unlink()
        r = run_cli(["enc.cb7", "--password", "testpw", "--quiet"], tmp)
        check(r.returncode == 0 and (tmp / "enc.4x.cbz").exists(),
              "encrypted: password reaches the extractor")
    else:
        print("SKIP: no 7z for the encrypted-archive test")

    print(f"\n{len(passed)} passed, {len(failed)} failed")
    if failed:
        print("failed:", ", ".join(failed))
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
