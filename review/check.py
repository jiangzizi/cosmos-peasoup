"""Entry point for a clean checkout. Only CPU operations, no network."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from sources import ROOT, digest, ensure, load

def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.check_output([sys.executable, "-B", str(ROOT / "review" / script), *args],
                                   text=True, cwd=ROOT, env=env)


def manifest():
    lines = (ROOT / "docs/SHA256SUMS").read_text().splitlines()
    for line in lines:
        signature, name = line.split("  ", 1)
        path = ROOT / name
        ensure(path.resolve() == path and path.is_relative_to(ROOT)
               and digest(path) == signature, "source or evidence changed: " + name)
    print(f"Archive OK | {len(lines)} tracked source and evidence files", flush=True)


def extra(folder, temp):
    pins = load(ROOT / "docs/artifacts.json")
    for name, sig in pins.items():
        ensure(digest(folder / name) == sig, "archive mismatch: " + name)
    # Permit only the named XML files. Never execute scripts from the zip.
    runs = load(ROOT / "experiments/fft25/manifest.json")["runs"]
    with zipfile.ZipFile(folder / "Peasoup-Lumen-2.zip") as z:
        for key in ("peasoup", "x25", "lumen2"):
            part = runs[key]["run_label"] + "/overview.xml"
            out = temp / part
            ensure(out.resolve().is_relative_to(temp), "unsafe path")
            out.parent.mkdir()
            out.write_bytes(z.read("peasoup-lumen-fast/results/" + part))
    return ["--xml-root", temp], ["--bundle", folder / "Lumen-Orbit-Veil-3.zip"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="optional directory with both pinned archives")
    args = parser.parse_args()
    manifest()
    print(run("sources.py").strip(), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        fft, veil = extra(args.archives.resolve(), Path(tmp).resolve()) if args.archives else ([], [])
        result = json.loads(run("fft25.py", *fft))
        ensure(result["verified"], "FFT25 replay failed")
        print("FFT25 OK | original XML checked={} | identical ranks={}/1000 | tie swap={} | "
              "equal-budget weak hits={}".format(
              result["xml_checked"], result["real"]["identical_positions"], result["real"]["tie_reorder"],
              {m: v["weak_hits"] for m, v in result["weak_common_budget"].items()}), flush=True)
        output = run("veil3.py", *veil)
        print(output.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
