#!/usr/bin/env python3
"""
pigeon_pairs.py: "what the bird sees -> how it changes its motion" pairs
from GPS tracks of real pigeon flocks.

Data: Papadopoulou M., Hildenbrandt H., Sankey D.W.E., Portugal S.J.,
Hemelrijk C.K. (2022). Data from: Emergence of splits and collective turns
in pigeon flocks under predation. Dryad, doi:10.5061/dryad.905qfttkc.
License CC0. Copy on Zenodo: record 6027115, file all_emp_data.csv.
43 flock flights of 7-34 pigeons each, GPS at 5 Hz, a robotic falcon attacks in some flights.

Each output row describes one bird at one moment in time:
  observation: its own speed, the K nearest neighbors
      (where they are and how they move relative to the bird), distance to the predator;
  action: how the bird changed its speed and where it turned
      over the next step (0.2 s by default).

Everything is in the bird's own frame: the fwd axis points where
it is flying, the left axis points left. The observation uses only
the past and present, never the future.

Usage:
    pip install numpy pandas
    python pigeon_pairs.py                    # download the data and build the pairs
    python pigeon_pairs.py --normalize        # dimensionless units for transfer to drones
    python pigeon_pairs.py --input all_emp_data.csv --jsonl

Output (the out/ folder by default):
    pairs.csv    the whole table, easy to look through
    pairs.npz    X, Y, feature names, train/val/test split
    pairs.jsonl  (with --jsonl) one record per line: {"observation": ..., "action": ...}
    info.json    parameters, scales, counts, source reference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ZENODO_RECORD = "6027115"
FILE_NAME = "all_emp_data.csv"
FILE_MD5 = "abaa894eb2f6ab44a0808e83ededf684"
URLS = [
    f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{FILE_NAME}/content",
    f"https://zenodo.org/records/{ZENODO_RECORD}/files/{FILE_NAME}?download=1",
]
CITATION = ("Papadopoulou et al. (2022), Data from: Emergence of splits and collective "
            "turns in pigeon flocks under predation, Dryad, doi:10.5061/dryad.905qfttkc (CC0)")

EARTH_R = 6_371_000.0   # m
PRED_CAP_M = 300.0      # beyond this the predator counts as "far"; same value when there is no predator
REQUIRED = ["study.flight", "pigeon", "time", "lat", "lon"]


# ---------------------------------------------------------------- download

def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path) -> Path:
    if dest.exists():
        print(f"File already exists: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    last_err = None
    for url in URLS:
        try:
            print(f"Downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "pigeon_pairs/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  failed: {e}")
    else:
        sys.exit(
            f"Could not download the data ({last_err}).\n"
            f"Download {FILE_NAME} by hand from https://zenodo.org/records/{ZENODO_RECORD}\n"
            f"and run: python pigeon_pairs.py --input path/to/{FILE_NAME}"
        )
    got = md5sum(dest)
    if got != FILE_MD5:
        print(f"WARNING: checksum {got} does not match {FILE_MD5}; the file may have changed.")
    return dest


def read_table(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        sys.exit(f"Columns {missing} are missing from the file. Found: {list(d.columns)}")
    return d


# ---------------------------------------------------------------- geometry

def flight_arrays(g: pd.DataFrame):
    """One flight -> arrays (T, N, 2) of coordinates in meters and (T, N) of distances to the predator."""
    lat0 = np.radians(g["lat"].mean())
    lon0 = np.radians(g["lon"].mean())
    x = (np.radians(g["lon"].to_numpy()) - lon0) * np.cos(lat0) * EARTH_R
    y = (np.radians(g["lat"].to_numpy()) - lat0) * EARTH_R

    t = g["time"].to_numpy(dtype=float)
    ut = np.unique(np.round(t, 4))
    dt = float(np.median(np.diff(ut))) if len(ut) > 1 else 0.2
    if abs(dt - 0.2) > 0.05:
        print(f"WARNING: flight {g['study.flight'].iloc[0]}: time step {dt:.3f}, expected 0.2 s")
    frame = np.round((t - t.min()) / dt).astype(int)

    ids, col = np.unique(g["pigeon"].astype(str).to_numpy(), return_inverse=True)
    T, N = frame.max() + 1, len(ids)
    pos = np.full((T, N, 2), np.nan)
    pos[frame, col] = np.stack([x, y], axis=-1)

    pred = np.full((T, N), np.nan)
    if "dist2pred" in g.columns:
        pred[frame, col] = pd.to_numeric(g["dist2pred"], errors="coerce").to_numpy()
    return pos, pred, ids, dt, t.min()


def to_body(vec: np.ndarray, u: np.ndarray):
    """Vectors vec (..., 2) into the bird frame with flight direction u (..., 2): (fwd, left)."""
    fwd = vec[..., 0] * u[..., 0] + vec[..., 1] * u[..., 1]
    left = u[..., 0] * vec[..., 1] - u[..., 1] * vec[..., 0]
    return fwd, left


def flight_pairs(pos, pred, dt, k, horizon, max_range, min_speed):
    """All observation->action pairs of one flight (physical units)."""
    T, N, _ = pos.shape
    vel = np.full_like(pos, np.nan)
    vel[1:] = (pos[1:] - pos[:-1]) / dt          # backward velocity: known to the bird "now"
    ok = np.all(np.isfinite(pos), -1) & np.all(np.isfinite(vel), -1)   # (T, N)

    rows = []
    for t in range(1, T - horizon):
        seen = np.where(ok[t])[0]
        if len(seen) == 0:
            continue
        v_now = vel[t]
        speed = np.linalg.norm(v_now, axis=-1)
        v_next = vel[t + horizon]
        for i in seen:
            if speed[i] < min_speed or not ok[t + horizon, i]:
                continue
            u = v_now[i] / speed[i]
            # --- neighbors
            others = seen[seen != i]
            rel = pos[t, others] - pos[t, i]
            dist = np.linalg.norm(rel, axis=-1)
            keep = dist <= max_range
            others, rel, dist = others[keep], rel[keep], dist[keep]
            order = np.argsort(dist)[:k]
            nb = np.zeros((k, 6))                 # fwd, left, vfwd, vleft, dist, valid
            if len(order):
                o = others[order]
                f, l = to_body(rel[order], u)
                vf, vl = to_body(v_now[o] - v_now[i], u)
                nb[:len(order)] = np.stack([f, l, vf, vl, dist[order], np.ones(len(order))], -1)
            # --- predator
            pd_i = pred[t, i]
            pred_present = float(np.isfinite(pd_i))
            pred_dist = min(pd_i, PRED_CAP_M) if pred_present else PRED_CAP_M
            # --- action
            vn = v_next[i]
            sn = np.linalg.norm(vn)
            turn = np.arctan2(u[0] * vn[1] - u[1] * vn[0], u[0] * vn[0] + u[1] * vn[1])
            acc_f, acc_l = to_body((vn - v_now[i]) / (horizon * dt), u)
            rows.append((t, i, speed[i], nb.ravel(), pred_present, pred_dist,
                         sn - speed[i], np.degrees(turn), np.degrees(turn) / (horizon * dt),
                         acc_f, acc_l, len(order)))
    return rows


# ---------------------------------------------------------------- assembly

def build(d: pd.DataFrame, args):
    nb_names = [f"nb{j + 1}_{q}" for j in range(args.k)
                for q in ("fwd", "left", "vfwd", "vleft", "dist", "valid")]
    obs_names = ["self_speed"] + nb_names + ["pred_present", "pred_dist"]
    act_names = ["act_dspeed", "act_turn_deg", "act_turn_rate_deg_s", "act_acc_fwd", "act_acc_left"]

    flights = sorted(d["study.flight"].unique(), key=lambda v: str(v))
    rng = np.random.default_rng(args.seed)
    shuffled = list(rng.permutation(len(flights)))
    n_test = max(1, round(len(flights) * 0.15))
    n_val = max(1, round(len(flights) * 0.15)) if len(flights) > 2 else 0
    split_of = {}
    for rank, idx in enumerate(shuffled):
        split_of[flights[idx]] = "test" if rank < n_test else ("val" if rank < n_test + n_val else "train")

    meta_rows, X, Y, scales = [], [], [], {}
    for fl in flights:
        g = d[d["study.flight"] == fl].drop_duplicates(subset=["pigeon", "time"])
        pos, pred, ids, dt, t0 = flight_arrays(g)
        rows = flight_pairs(pos, pred, dt, args.k, args.horizon, args.max_range, args.min_speed)
        if not rows:
            continue
        cond = "predator" if "condition" in g and str(g["condition"].iloc[0]).lower().startswith("p") else "control"
        size = "big" if "small.big" in g and str(g["small.big"].iloc[0]).lower().startswith("b") else "small"

        sp = np.array([r[2] for r in rows])
        nn = np.array([r[3][4] for r in rows if r[11] > 0])
        L = float(np.median(nn)) if len(nn) else 1.0     # characteristic length: distance to the nearest neighbor
        S = float(np.median(sp))                          # characteristic speed
        scales[str(fl)] = {"length_m": L, "speed_m_s": S, "time_s": L / S, "dt_s": dt}

        for (t, i, s, nb, pp, pdist, dsp, tdeg, trate, af, al, n_nb) in rows:
            nb = nb.reshape(args.k, 6).copy()
            obs_pred = pdist
            if args.normalize:
                s, dsp = s / S, dsp / S
                nb[:, [0, 1, 4]] /= L
                nb[:, [2, 3]] /= S
                obs_pred = pdist / L
                af, al = af / (S * S / L), al / (S * S / L)
                trate = trate * (L / S)                   # degrees per characteristic time
            X.append(np.concatenate([[s], nb.ravel(), [pp, obs_pred]]))
            Y.append([dsp, tdeg, trate, af, al])
            meta_rows.append((str(fl), str(ids[i]), round(t0 + t * dt, 3), cond, size,
                              split_of[fl], n_nb))

    if not X:
        sys.exit("No pairs were produced: check the file and the parameters (--min-speed, --max-range).")
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    meta = pd.DataFrame(meta_rows, columns=["flight", "bird", "time", "condition", "flock_size",
                                            "split", "n_neighbours"])
    return X, Y, meta, obs_names, act_names, scales


def linear_baseline(X, Y, split, act_names):
    """R^2 of a simple linear regression train -> test: the bar a model has to beat."""
    tr, te = split == "train", split == "test"
    if tr.sum() < X.shape[1] + 2 or te.sum() < 2:
        return {}
    A = np.c_[X[tr], np.ones(tr.sum())]
    W, *_ = np.linalg.lstsq(A, Y[tr], rcond=None)
    P = np.c_[X[te], np.ones(te.sum())] @ W
    out = {}
    for j, name in enumerate(act_names):
        ss_res = float(np.sum((Y[te, j] - P[:, j]) ** 2))
        ss_tot = float(np.sum((Y[te, j] - Y[tr, j].mean()) ** 2))
        out[name] = round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else None
    return out


def write_jsonl(path, X, Y, meta, obs_names, act_names, k):
    idx = {n: j for j, n in enumerate(obs_names)}
    with open(path, "w", encoding="utf-8") as f:
        for r in range(len(X)):
            x = X[r]
            nbs = []
            for j in range(1, k + 1):
                if x[idx[f"nb{j}_valid"]] < 0.5:
                    break
                nbs.append({q: round(float(x[idx[f"nb{j}_{q}"]]), 4)
                            for q in ("fwd", "left", "vfwd", "vleft", "dist")})
            rec = {
                "flight": meta.at[r, "flight"], "bird": meta.at[r, "bird"],
                "time": float(meta.at[r, "time"]), "split": meta.at[r, "split"],
                "observation": {
                    "self_speed": round(float(x[0]), 4),
                    "neighbours": nbs,
                    "predator": {"present": bool(x[idx["pred_present"]] > 0.5),
                                 "dist": round(float(x[idx["pred_dist"]]), 3)},
                },
                "action": {n.removeprefix("act_"): round(float(Y[r, j]), 4)
                           for j, n in enumerate(act_names)},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description="Observation -> action pairs from pigeon flock tracks.")
    p.add_argument("--input", type=Path, help="a ready all_emp_data.csv (otherwise download from Zenodo)")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="where to download (data/)")
    p.add_argument("--out", type=Path, default=Path("out"), help="output folder (out/)")
    p.add_argument("--k", type=int, default=7, help="how many nearest neighbors a bird sees (7)")
    p.add_argument("--horizon", type=int, default=1, help="how many steps ahead the action is (1 step = 0.2 s)")
    p.add_argument("--max-range", type=float, default=100.0, help="neighbors beyond this many meters are not seen (100)")
    p.add_argument("--min-speed", type=float, default=3.0, help="slower than this, m/s: the bird is not flying, skip the row (3)")
    p.add_argument("--normalize", action="store_true",
                   help="dimensionless units: lengths / median nearest-neighbor distance, speeds / median speed")
    p.add_argument("--jsonl", action="store_true", help="also write pairs.jsonl for agent models")
    p.add_argument("--seed", type=int, default=0, help="seed for splitting flights into train/val/test")
    args = p.parse_args(argv)

    path = args.input or download(args.data_dir / FILE_NAME)
    d = read_table(path)
    print(f"Read {len(d):,} rows, flights: {d['study.flight'].nunique()}")

    X, Y, meta, obs_names, act_names, scales = build(d, args)
    args.out.mkdir(parents=True, exist_ok=True)

    table = pd.concat([meta, pd.DataFrame(X, columns=obs_names), pd.DataFrame(Y, columns=act_names)], axis=1)
    table.to_csv(args.out / "pairs.csv", index=False)
    np.savez_compressed(args.out / "pairs.npz", X=X, Y=Y,
                        feature_names=np.array(obs_names), action_names=np.array(act_names),
                        flight=meta["flight"].to_numpy(dtype=str), bird=meta["bird"].to_numpy(dtype=str),
                        time=meta["time"].to_numpy(dtype=float), split=meta["split"].to_numpy(dtype=str))
    if args.jsonl:
        write_jsonl(args.out / "pairs.jsonl", X, Y, meta, obs_names, act_names, args.k)

    base = linear_baseline(X, Y, meta["split"].to_numpy(), act_names)
    units = "dimensionless" if args.normalize else "m, m/s, m/s^2, degrees"
    info = {
        "source": CITATION,
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "units": units,
        "rows": int(len(X)),
        "rows_by_split": meta["split"].value_counts().to_dict(),
        "flights_by_split": meta.groupby("split")["flight"].nunique().to_dict(),
        "observation": obs_names,
        "action": act_names,
        "flight_scales": scales,
        "linear_baseline_r2_test": base,
    }
    (args.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDone: {len(X):,} pairs in {args.out}/  (units: {units})")
    for s in ("train", "val", "test"):
        print(f"  {s:5s}: {info['rows_by_split'].get(s, 0):>7,} pairs, flights {info['flights_by_split'].get(s, 0)}")
    print(f"  observation: {len(obs_names)} numbers, action: {len(act_names)} numbers")
    print(f"  median speed {np.median(X[:, 0]):.2f}, median |turn| per step "
          f"{np.median(np.abs(Y[:, 1])):.2f}°")
    if base:
        print("  R^2 of a linear model on test (the bar your model has to beat):")
        for n, r in base.items():
            print(f"    {n:22s} {r}")


if __name__ == "__main__":
    main()
