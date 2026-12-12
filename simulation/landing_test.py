#!/usr/bin/env python3
"""
landing_test.py: hard landing of the X500 (and X690) with different landing gear in MuJoCo.

The drone drops with motors off: touchdown at about 2 m/s down
and with a set horizontal speed, forward (along the skis) or sideways.
Compared: straight skids, skis with curved tips, and skis with wheels.

    python landing_test.py
    python landing_test.py --drone x690     # long-endurance drone: 3.9 kg, legs at +/-58 mm, skis with wheels

This is a rough model: tires are soft contacts, ground friction is like grass
or dirt (1.0), the frame is perfectly rigid. It shows the trend,
it does not replace a test on a real drone.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco                                   # noqa: E402
import drone_flock_sim as D                     # noqa: E402

GEARS = {"skids": "straight skids", "skis": "skis with curved tips", "skis_wheels": "skis + wheels"}
LOWEST = {"skids": -.22, "skis": -.22, "skis_wheels": -.24}     # lowest point of the gear relative to the center
LOWEST_X690 = -.253


def drop(gear: str, vh: float, sideways: bool, vz: float = 1.5, h: float = 0.12, T: float = 3.0, drone: str = "x500"):
    spec = D.DRONES[drone]
    low = LOWEST_X690 if drone == "x690" else LOWEST[gear]
    xml = D.build_xml(1, np.array([[0, 0, h - low]]), drone, spec, spec["mass"], spec["f_max"],
                      None, False, 320, 240, gear)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    bid, dof = m.body("d0").id, m.jnt_dofadr[m.joint("d0_free").id]
    d.qvel[dof:dof + 3] = [0, vh, -vz] if sideways else [vh, 0, -vz]
    steps, dt = int(T / m.opt.timestep), m.opt.timestep
    vz_prev, peak, max_tilt, x_touch = d.qvel[dof + 2], 0.0, 0.0, None
    for _ in range(steps):
        mujoco.mj_step(m, d)
        vz_now = d.qvel[dof + 2]
        peak = max(peak, (vz_now - vz_prev) / dt / 9.81)
        vz_prev = vz_now
        if x_touch is None and d.ncon > 0:
            x_touch = d.xpos[bid, :2].copy()
        up = d.xmat[bid].reshape(3, 3)[:, 2]
        max_tilt = max(max_tilt, np.degrees(np.arccos(np.clip(up[2], -1, 1))))
    up = d.xmat[bid].reshape(3, 3)[:, 2]
    final_tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
    run = float(np.linalg.norm(d.xpos[bid, :2] - x_touch)) if x_touch is not None else 0.0
    v_end = float(np.linalg.norm(d.qvel[dof:dof + 2]))
    return dict(flipped=final_tilt > 60, max_tilt=max_tilt, peak_g=peak, run=run, v_end=v_end)


def main():
    drone = "x690" if "--drone" in sys.argv and sys.argv[sys.argv.index("--drone") + 1] == "x690" else "x500"
    gears = {"skis_wheels": GEARS["skis_wheels"]} if drone == "x690" else GEARS
    print(f"Hard landing {drone.upper()} (touchdown ~2 m/s down), motors off, 3 s after touchdown\n")
    for sideways in (False, True):
        print("Horizontal speed " + ("SIDEWAYS (across the skis)" if sideways else "FORWARD (along the skis)"))
        print(f"{'landing gear':26s} {'v, m/s':>6s} {'flipped':>13s} {'max tilt':>11s} {'impact, g':>8s} "
              f"{'roll-out, m':>14s} {'final speed':>17s}")
        for gear, name in gears.items():
            for vh in (0.0, 1.0, 2.0, 3.0):
                r = drop(gear, vh, sideways, drone=drone)
                print(f"{name:26s} {vh:6.1f} {'YES' if r['flipped'] else 'no':>13s} {r['max_tilt']:10.0f}° "
                      f"{r['peak_g']:8.1f} {r['run']:14.2f} {r['v_end']:15.2f} m/s")
        print()


if __name__ == "__main__":
    main()
