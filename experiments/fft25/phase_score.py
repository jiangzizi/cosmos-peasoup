"""Exact constants and phase-matching functions from ref/bench/real_score.py.
Only the CSV/XML adapters, CLI and reporting wrapper are omitted.
The complete original module's SHA-256 is recorded in manifest.json.
"""
import numpy as np

TAU = 2 * np.pi
N = 2**25
POINTS = 1024
DAY = 86400


def predict(obs, ref, t):
    """Reference timing used by recall26/src/reference.py and channels.py."""
    span = (39931904 // 512) * 512 * float(obs["tsamp"])
    if ref["model"] == "single":
        return np.zeros_like(t)
    if ref["model"] == "accel":
        return -0.5 * ref["accel"] / 299792458.0 * (t - span / 2)**2
    w = TAU / (ref["pb"] * DAY)
    dt = np.zeros_like(t)
    if ref["model"] == "circular":
        for _ in range(4):
            dt = -ref["x"] * np.sin((t - span / 2 + dt) * w + ref["phi"])
        return dt
    if ref["model"] != "known":
        raise ValueError(ref["model"])
    asc = "TASC" in ref
    t0 = ((obs["ref_tdb"] - ref["TASC" if asc else "T0"]) * DAY
          - 4148.808 * ref["dmcat"] / 1708.5517578125**2)
    om = np.deg2rad(ref.get("OM", 0) + ref.get("OMDOT", 0) * t0 / 31557600)
    if asc and "EPS1" in ref:
        om = np.arctan2(ref["EPS1"], ref["EPS2"])
    e = ref["e"]
    for _ in range(4):
        v = t0 + t + dt
        if "FB0" in ref:
            m = TAU * v * (ref["FB0"] + v * (ref.get("FB1", 0) / 2
                           + v * (ref.get("FB2", 0) / 6 + v * ref.get("FB3", 0) / 24)))
        else:
            pd = ref.get("PBDOT", 0)
            if abs(pd) > 1e-6:
                pd *= 1e-12
            m = w * v - 0.5 * TAU * pd * (w * v / TAU)**2
        if asc:
            m -= om
        E = m.copy()
        for _ in range(9):
            E -= (E - e * np.sin(E) - m) / (1 - e * np.cos(E))
        dt = (-ref["x"] * ((np.cos(E) - e) * np.sin(om)
              + np.sqrt(1 - e**2) * np.sin(E) * np.cos(om)) - ref.get("GAMMA", 0) * np.sin(E))
    return dt


def match(obs, data):
    """Evaluate at the spin fundamental using the full X-25 search aperture."""
    f, dm, score, pb, x, phi = data.T
    w = TAU / (np.where(pb == 0, 1.0, pb) * DAY)
    phi = np.deg2rad(phi)
    duration = N * float(obs["tsamp"])

    def observe(idx, u):
        t = u + x[idx, None] * (np.sin(w[idx, None] * u - phi[idx, None])
                               + np.sin(phi[idx, None]))
        return t + np.polynomial.polynomial.polyval(t / 12000.0, obs["coef"])

    ends = np.array([0.0, duration])
    t = observe(slice(None), ends)
    fmean = f * duration / (t[:, 1] - t[:, 0])
    u = (np.arange(POINTS) + 0.5) * (duration / POINTS)
    results = {}
    for name, ref in obs["labels"].items():
        r = ends + predict(obs, ref, ends)
        target = ref["freq"] * (r[1] - r[0]) / duration
        ddm = np.abs(dm - ref["dm"])
        idx = np.flatnonzero((ddm <= 0.75) & (np.abs(fmean - target) <= 0.00065))
        first, strict = None, None
        for i in range(0, len(idx), 256):
            q = idx[i:i + 256]
            t = observe(q, u)
            cycles = ref["freq"] * (t + predict(obs, ref, t)) - f[q, None] * u
            resolved = np.max(np.abs(np.diff(cycles, axis=1)), axis=1) <= 0.45
            rho = np.abs(np.mean(np.exp(1j * TAU * cycles), axis=1))
            for j in np.flatnonzero(resolved & (rho >= 0.70)):
                z = q[j]
                rec = dict(rank=int(z) + 1, frequency_hz=float(f[z]), dm=float(dm[z]),
                           score=float(score[z]), coherence=float(rho[j]))
                if first is None:
                    first = rec
                if strict is None and rho[j] >= 0.90 and ddm[z] <= 0.50:
                    strict = rec
            if strict is not None:
                break
        results[name] = dict(first=first, strict=strict)
    return results
