#!/usr/bin/env python3
"""
wind_test.py: can the drone hold position in gusty wind, using the same wind model as drone_flock_sim.py.

One drone hovers at a point at 4 m (like PX4 Position mode) for 30 s. The wind blows from the side (along Y),
gusts are 35% of the mean wind, turbulence 12%. Compared:
  * with and without fairings (Cd*S estimated from the 3D model);
  * with wind compensation in the controller (like the PX4 velocity integrator) and without it;
  * nose along the course and nose into the wind (--yaw air);
  * tilt limit 35 deg (as in the flock simulation) and 45 deg (PX4 default).

    python wind_test.py                       # X500 (first drone, estimated parameters)
    python wind_test.py --drone x690          # long-endurance drone: 690 mm frame, 18" props, Li-ion
    python wind_test.py --rotor-drag 0.4      # if the props brake harder than estimated
For the X690 it also prints power and flight time on the battery in that wind (from T-Motor test data).

This is a model with estimated coefficients, not a flight test. It shows where the limit is and what moves it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone_flock_sim as D            # noqa: E402

CASES = [("faired, wind compensation", dict(body="faired")),
         ("bare frame, wind compensation", dict(body="bare")),
         ("faired, NO compensation", dict(body="faired", wind_comp=False)),
         ("faired, nose into the wind", dict(body="faired", yaw="air")),
         ("faired, tilt limit 45 deg (PX4 default)", dict(body="faired", tilt_max=45.0))]
WINDS = [0, 4, 8, 10, 12, 14, 16, 18, 20]


class HoverSim(D.FlockSim):
    """Hold the point (0, 0, 4 m) instead of flocking."""

    def desired_acc(self, p, v, u, t):
        acc = np.zeros((len(p), 3))
        z_ref = 4.0 * np.clip((t - 1.0) / 3.0, 0, 1)
        acc[:, 2] = 2.5 * (z_ref - p[:, 2]) - 2.0 * v[:, 2]
        acc[:, :2] = 1.2 * (0 - p[:, :2]) - 2.2 * v[:, :2]
        return acc


def run(wind, opts, rotor_drag, seed, drone="x500"):
    argv = ["--n", "1", "--duration", "30", "--wind", str(wind), "--wind-dir", "90", "--drone", drone,
            "--gust", str(0.35 * wind), "--turb", str(0.12 * wind), "--seed", str(seed)]
    if rotor_drag is not None:
        argv += ["--rotor-drag", str(rotor_drag)]
    a = D.build_parser().parse_args(argv)
    for k, val in opts.items():
        setattr(a, k, val)
    sim = HoverSim(a)
    err, tilt, sat = [], [], []
    orig = sim.motors

    def motors(acc, v, R, w, u, t):
        f = orig(acc, v, R, w, u, t)
        if t > 10.0:
            p = sim.data.xpos[sim.bid]
            err.append(float(np.linalg.norm(p[0, :2])))
            tilt.append(float(np.degrees(np.arccos(np.clip(R[0, 2, 2], -1, 1)))))
            sat.append(float((f >= 0.98 * sim.f_max).mean()))
        return f
    sim.motors = motors
    sim.run()
    blown = bool(sim.crashed.any()) or (max(err) > 5.0 if err else True)
    out = dict(err_mean=np.mean(err), err_max=np.max(err), tilt_mean=np.mean(tilt), tilt_max=np.max(tilt),
               sat=100 * np.mean(sat), blown=blown)
    out.update(D.power_summary(sim))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--rotor-drag", type=float, default=None, help="1/s; default is the estimate for the chosen drone")
    ap.add_argument("--drone", choices=["x500", "x690"], default="x500")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sp = D.DRONES[a.drone]
    rd = a.rotor_drag if a.rotor_drag is not None else sp.get("rotor_drag", 0.25)
    print(f"{sp['title']}: holds a point at 4 m, side wind + 35% gusts + 12% turbulence, 30 s; "
          f"thrust up to {4 * sp['f_max']:.0f} N, rotor drag {rd} 1/s (estimate)\n")
    for name, opts in CASES:
        print(name)
        pw = "power" in sp
        print(f"  {'wind, m/s':>10s} {'drift, m (mean/max)':>22s} {'tilt, deg (mean/max)':>24s} {'motors saturated':>18s}"
              + (f" {'power, W':>13s} {'time, min':>11s}" if pw else ""))
        for wnd in WINDS:
            r = run(wnd, opts, a.rotor_drag, a.seed, a.drone)
            flag = "   BLOWN AWAY" if r["blown"] else ""
            extra = f" {r['power_mean_w']:13.0f} {r['endurance_min']:11.0f}" if pw and "power_mean_w" in r else ""
            print(f"  {wnd:10.0f} {r['err_mean']:10.2f} / {r['err_max']:5.2f}   {r['tilt_mean']:12.1f} / {r['tilt_max']:5.1f}"
                  f"   {r['sat']:14.1f}%" + extra + flag)
        print()


if __name__ == "__main__":
    main()
