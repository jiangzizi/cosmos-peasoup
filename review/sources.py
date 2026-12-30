"""Check the published source boundary. Generate Lumen translation units off-tree."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "baselines" / "peasoup"
X25 = ROOT / "baselines" / "peasoup-x25"
LUMEN = ROOT / "pipelines" / "lumen2"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def copy(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        ".DS_Store", "__pycache__", "*.pyc", "*.o", "bin", "obj", "build", "work", "lib"
    ))


def check_files():
    original, x, lumen = [load(p / "source.json") for p in (BASE, X25, LUMEN)]
    for name, h in original["matched_sources"].items():
        ensure(digest(BASE / name) == h, name)
    trial = load(ROOT / "experiments/fft25/manifest.json")
    for key, record, exe in [("peasoup", original, "peasoup"), ("x25", x, "peasoup"),
                             ("lumen2", lumen, "lumen2")]:
        ensure(trial["runs"][key]["binary_sha256"] == record["runtime_sha256"][exe], key)
    ensure(original["runtime_sha256"]["libdedisp"] != x["runtime_sha256"]["libdedisp"]
           == lumen["runtime_sha256"]["libdedisp"], "libdedisp mismatch")
    inputs = ROOT / "experiments/fft25/inputs"
    for name, expected in trial["full_input"]["sha256"].items():
        if not name.endswith(".fil"):
            ensure(digest(inputs / name) == expected, name)
    ensure(len((inputs / "n_21_bank.txt").read_text().splitlines()) == 20000, "template rows")
    ensure(list(map(float, (inputs / "n_21_dm_file.txt").read_text().split()))
           == trial["full_input"]["dm_trials"], "DM grid")
    return lumen


def generate(dst):
    record = check_files()
    copy(LUMEN, dst)
    copy(X25, dst / "ref/x25")
    (dst / "build").mkdir()
    for args in [("ref/src/prepare.py", "ref/x25", "ref/work"), ("src/generate.py",), ("src/main.py",)]:
        subprocess.run([sys.executable, "-B", *args], check=True, cwd=dst)
    for name, h in record["generated_sha256"].items():
        ensure(digest(dst / name) == h, name)
    return len(record["generated_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, help="keep the generated source in a new directory")
    args = cli.parse_args()
    if args.stage:
        out = args.stage.resolve()
        ensure(not out.exists() and not out.is_relative_to(LUMEN), "choose a new directory outside pipelines/lumen2")
        n = generate(out)
    else:
        with tempfile.TemporaryDirectory() as td:
            n = generate(Path(td) / "lumen2")
    print(f"Sources OK | Peasoup / X-25 / Lumen 2 | {n} generated files match | 20,000 orbits x 20 DMs")
