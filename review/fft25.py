"""Offline FFT25 evidence audit. No GPU, network, raw signals, or timing run."""
import argparse
import csv
import hashlib
import json
import math
import runpy
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "fft25"
METHODS = ("peasoup", "x25", "lumen2")
FIELDS = "period opt_period dm acc jerk pb a1 phi t0 omega ecc nh snr folded_snr is_adjacent is_physical ddm_count_ratio ddm_snr_ratio nassoc".split()
BUDGETS = ("30", "100", "300", "1000", "common")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"SHA-256 mismatch in {path.name}")


def table(name):
    with (ROOT / name).open(newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def candidates(method, run, xml_root):
    path = ROOT / "candidates" / f"{method}.csv"
    verify_file(path, run["csv_sha256"])
    with path.open(newline="") as file:
        reader = csv.reader(file)
        check(next(reader) == FIELDS, f"{method} schema")
        rows = list(map(tuple, reader))
    check(len(rows) == run["exported"] == 1000 and all(len(r) == 19 for r in rows), f"{method} shape")
    if xml_root:
        xml = xml_root / run["run_label"] / "overview.xml"
        verify_file(xml, run["xml_sha256"])
        items = ET.parse(xml).findall("candidates/candidate")
        check(len(items) == len(rows), f"{method} XML length")
        for i, (el, row) in enumerate(zip(items, rows)):
            check(el.attrib == {"id": str(i)} and [v.tag for v in el] == FIELDS
                  and tuple(v.text for v in el) == row, f"{method} XML row {i + 1}")
    return rows


def verify_real(metadata, xml_root):
    verify_file(ROOT / "phase_score.py", metadata["scorer_sha256"])
    verify_file(ROOT / "n21.json", metadata["reference_sha256"])
    match = runpy.run_path(str(ROOT / "phase_score.py"))["match"]
    obs = json.loads((ROOT / "n21.json").read_text())
    grid = metadata["full_input"]["dm_trials"]
    check(grid == [n / 10 for n in range(2375, 2395)], "DM grid")
    names = table("known_sources.csv")
    check(len(names) == len(obs["labels"]) == 22 and {r["name"] for r in names} == set(obs["labels"]),
          "reference names")
    saved = table("full.csv")
    check([r["method"] for r in saved] == list(METHODS), "full methods")
    exports, result = {}, {}
    for row in saved:
        m = row["method"]
        run = metadata["runs"][m]
        exports[m] = candidates(m, run, xml_root)
        a = np.array(exports[m], dtype=float)
        check(np.isfinite(a).all() and (a[:, 0] > 0).all() and not a[:, [3, 4, 10]].any()
              and (np.diff(a[:, 12]) <= 0).all(), f"{m} circular search and score order")
        # XML period in seconds, pb in days, a1 in light-seconds, phi in degrees.
        proposal = np.column_stack([1 / a[:, 0], a[:, [2, 12, 5, 6, 7]]])
        hits = match(obs, proposal)
        ranks, in_grid = [], []
        for known in names:
            label = known["name"]
            dm = obs["labels"][label]["dm"]
            eligible = min(grid) <= dm <= max(grid)
            check(dm == float(known["dm"]) and eligible == bool(int(known["in_dm"])), f"{label} DM")
            first = hits[label]["first"]
            rank = first["rank"] if first else None
            check((int(known[m + "_rank"]) if known[m + "_rank"] else None) == rank, f"{m}/{label} rank")
            value = known[m + "_coherence"]
            check(math.isclose(first["coherence"], float(value), abs_tol=1e-10) if first else not value,
                  f"{m}/{label} coherence")
            ranks.append(rank or math.inf)
            if eligible:
                in_grid.append(int(first is not None))
        counts = {f"top{k}": sum(rank <= k for rank in ranks) for k in (10, 30, 100, 1000)}
        counts.update(in_dm=sum(in_grid), in_dm_n=len(in_grid), known=len(ranks), exported=len(a))
        check(all(v == int(row[k]) for k, v in counts.items()), f"{m} totals")
        check(all(float(row[k]) == run[k] for k in ("wall_s", "dedisp_s", "search_s")), f"{m} archived times")
        result[m] = counts
    left, right = exports["peasoup"], exports["x25"]
    check(Counter(left) == Counter(right), "Peasoup and X-25 candidate multisets")
    moved = [i + 1 for i, (x, y) in enumerate(zip(left, right)) if x != y]
    check(moved == [845, 846] and all(x[12] == y[12] for x, y in zip(left, right)), "tie ranks")
    return {"counts": result, "identical_positions": len(left) - len(moved), "tie_reorder": moved}


def verify_injections(metadata):
    groups = defaultdict(list)
    for row in table("weak_by_signal.csv"):
        groups[row["group"]].append(row)
    check(len(groups) == 8 and set(groups) == set(metadata["injection_groups"]), "injection groups")
    totals = defaultdict(Counter)
    measured = {}
    for group, signals in groups.items():
        lengths = metadata["injection_groups"][group]["exported"]
        check(set(lengths) == {*METHODS, "x25_low"}, f"{group} method coverage")
        common = min(100, min(lengths.values()))
        check(sorted(int(r["number"]) for r in signals) == list(range(1, 97)), f"{group} signal IDs")
        weak = [float(r["snr"]) <= 9 for r in signals]
        check(sum(weak) == 64 and all(int(r["common"]) == common and int(r["weak"]) == v
              for r, v in zip(signals, weak)), f"{group} weak mask or common budget")
        for method, exported in lengths.items():
            ranks = [int(r[method]) if r[method] else math.inf for r in signals]
            check(all(1 <= x <= exported or x == math.inf for x in ranks), f"{group}/{method} rank range")
            for k in BUDGETS:
                cap = common if k == "common" else min(int(k), exported)
                matched = [r <= cap for r in ranks]
                counts = dict(reviewed=cap, hits=sum(matched), n=len(signals), weak_n=sum(weak),
                              weak_hits=sum(m and w for m, w in zip(matched, weak)))
                measured[group, method, k] = counts
                totals[method, k].update(counts)
    for source, expected, keys in [("weak_by_group.csv", measured, ("group", "method", "k")),
                                   ("weak.csv", totals, ("method", "k"))]:
        rows = table(source)
        check(len(rows) == len(expected), f"{source} row count")
        seen = set()
        for r in rows:
            key = tuple(r[k] for k in keys)
            check(key in expected and key not in seen, f"{source} unknown or duplicate entry {key}")
            check(all(int(r[k]) == v for k, v in expected[key].items()), f"{source} {key}")
            seen.add(key)
    return {m: {k: counts[k] for k in ("reviewed", "weak_hits", "weak_n")}
            for (m, cutoff), counts in totals.items() if cutoff == "common"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-root", type=Path, help="optional original results directory with the three overview.xml files")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "manifest.json").read_text())
    for name, signature in metadata["source_sha256"].items():
        if name.endswith(".csv"):
            verify_file(ROOT / name, signature)
    real = verify_real(metadata, args.xml_root)
    weak = verify_injections(metadata)
    print(json.dumps({"verified": True, "xml_checked": bool(args.xml_root), "real": real,
                      "weak_common_budget": weak, "timing": "archived only"}, indent=2))


if __name__ == "__main__":
    main()
