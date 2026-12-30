"""Recreate the locked Veil 3 layout in a scratch directory. No raw data or GPU."""
import argparse
import csv
import importlib
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from sources import ROOT, copy, digest, ensure, load

CODE = ROOT / "pipelines/veil3"
EXP = ROOT / "experiments/veil3"
PIN = load(CODE / "source.json")


def stage(dst, bundle=None):
    ensure(not dst.exists(), "choose a new output directory")
    copy(CODE, dst)
    for piece in ["input", "results"]:
        copy(EXP / piece, dst / piece)
    if bundle:
        sha = load(ROOT / "docs/artifacts.json")[PIN["archive"]]
        ensure(digest(bundle) == sha, "unrecognized Veil 3 archive")
        with zipfile.ZipFile(bundle) as z:
            for fname, expected in PIN["audit_extra"].items():
                name = "results/veil3/" + fname
                dest = dst / name
                dest.write_bytes(z.read("Veil-3/" + name))
                ensure(digest(dest) == expected, fname)


def benchmark(work):
    # The original report writer creates files solely in the disposable tree.
    import v3_bench_report
    got = v3_bench_report.run()
    ensure(got["verified"], "benchmark")
    with (EXP / "expected/benchmark.csv").open(newline="") as fp:
        expected = list(csv.DictReader(fp))
    with (work / "report/veil3/benchmark.csv").open(newline="") as fp:
        actual = list(csv.DictReader(fp))
    ensure(len(expected) == len(actual) == 24, "benchmark size")
    for i, (a, b) in enumerate(zip(expected, actual)):
        ensure(a.keys() == b.keys(), "benchmark schema")
        for k in a:
            if a[k] != b[k]:
                ensure(math.isclose(float(a[k]), float(b[k]), rel_tol=1e-12, abs_tol=1e-12),
                       f"benchmark row {i+1}, {k}")
    return [got["counts"][str(k)]["polish"]["final"]["mode_source_matches"] for k in (1, 183)]


def light(v):
    """Recompute the primary test without the large per-channel and null arrays."""
    lock = v.load("lock.json")
    ensure(v.digest(v.D / "lock.json") == v.SHA_LOCK == PIN["frozen_sha256"], "lock")
    ensure(set(lock["hashes"]) == v.LOCK, "lock members")
    for file, sig in lock["hashes"].items():
        ensure(v.digest(v.ROOT / file) == sig, file)
    _, science, controls = v.selection()
    rows = science + controls
    ensure((len(science), len(controls)) == (96, 8), "candidate/control counts")
    weights = []
    for day in v.DAYS:
        m = v.load("test" + day + ".json")
        data = v.D / f"test{day}.npz"
        ensure(m["lock"] == v.SHA_LOCK and m["sha"] == digest(data)
               and m["targets"] == digest(v.D / "locked.csv"), "coefficient metadata")
        with np.load(data, allow_pickle=False) as a:
            ensure(a["ids"].tolist() == [r["id"] for r in rows], "candidate order")
            z = a["coeff"]
        ensure(z.shape == (len(rows), 8, 76) and np.isfinite(z).all(), "coefficient shape")
        weights.append(np.stack([v.project(z=u, r=r, d=day) for r, u in zip(rows, z)]))
    obs = v.statistic(*(w.sum(axis=1) for w in weights))
    saved = v.load("score.json")
    ensure((saved["seed"], saved["masks"], saved["n"]) == (v.SEED, v.B, v.N), "test settings")
    rng = np.random.Generator(np.random.PCG64(v.SEED))
    maxima = []
    counts = np.zeros(len(rows), "i8")
    for i in range(0, v.B, 4096):
        signs = 2. * rng.integers(0, 2, size=(2, 4096, 19), dtype="i1") - 1.
        if i == 0:
            signs[:, 0, :] = 1.
        scores = v.statistic(*(np.einsum("ij,kj->ik", s, w) for s, w in zip(signs, weights)))
        maxima.append(scores[:, :v.N].max(axis=1))
        counts += np.count_nonzero(scores >= obs - 1e-12, axis=0)
    maxima = np.concatenate(maxima)
    check = {r["id"]: r for r in v.rows("tested.csv") + v.rows("positives.csv")}
    for i, r in enumerate(rows):
        b = check[r["id"]]
        ensure(abs(float(b["test_stat"]) - obs[i]) < 1e-10 and int(b["individual_ge"]) == counts[i]
               and float(b["individual_p"]) == counts[i] / v.B, "individual test " + r["id"])
        if i < v.N:
            ge = int(np.sum(maxima >= obs[i] - 1e-12))
            ensure(int(b["family_ge"]) == ge and float(b["family_p"]) == ge / v.B,
                   "family test " + r["id"])
    best = int(obs[:v.N].argmax())
    ge = int(np.sum(maxima >= obs[best] - 1e-12))
    ensure(saved["best_id"] == rows[best]["id"] and saved["ge"] == ge and saved["p"] == ge/v.B,
           "primary outcome")
    return saved


def run(work, bundle):
    stage(work, bundle)
    sys.path.insert(0, str(work / "src"))
    v = importlib.import_module("v3_verify")
    k1, k183 = benchmark(work)
    s = light(v)
    if bundle:
        audit = v.audit()
        ensure(audit["verified"] and audit["best"]["family_ge"] == s["ge"], "extended audit")
    print(f"Veil 3 OK | known frequency tiles K1={k1}/4 K183={k183}/4 | "
          f"{s['best_id']} | {s['ge']}/{s['masks']} = {s['p']:.4%} | "
          f"channel arrays checked={bool(bundle)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, help="optional pinned Lumen-Orbit-Veil-3.zip")
    cli.add_argument("--stage", type=Path, help="keep the reconstructed tree in a new scratch directory")
    args = cli.parse_args()
    if args.stage:
        dest = args.stage.resolve()
        ensure(not dest.is_relative_to(CODE) and not dest.is_relative_to(EXP), "choose a separate directory")
        run(dest, args.bundle)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp).resolve() / "veil3", args.bundle)
