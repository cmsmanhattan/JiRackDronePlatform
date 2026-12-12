#!/usr/bin/env python3
"""
drone_flock_sim.py: a quadcopter flock in MuJoCo that follows "bird" rules.

Drone: Skydio X2 from MuJoCo Menagerie (Apache-2.0), ~1.3 kg, ~46 cm diagonal,
close in size to an X500-class quadcopter. Each drone is driven by three layers:

  1. POLICY (your AI model or the built-in "bird" rules) looks at its
     neighbors the way a pigeon does in pigeon_pairs.py and every 0.2 s outputs
     an acceleration (forward, left) in the frame of its own motion.
  2. SAFETY LAYER holds altitude, keeps drones at least ~1 m apart,
     inside the fence and below the speed limit. It is always on,
     even when the policy makes a mistake.
  3. FLIGHT CONTROLLER (200 Hz) turns the wanted acceleration into the thrust
     of the four motors, the way PX4 does on a real drone.

WIND (--wind, --gust, --turb): mean wind, "1 - cos" gusts lasting 1.5-4 s, and turbulence.
Each drone feels body drag (Cd*S from the 3D model, with or without fairings:
--body) and rotor drag (linear in airspeed, --rotor-drag is an estimate).
The controller estimates the wind from the gap between measured and expected acceleration and cancels it,
like the velocity integrator in PX4 (--no-wind-comp turns it off). --yaw air turns the nose into
the oncoming air, like a bird. When training a model, leave out --wind-dir: the wind direction
is then random, and different for every --seed. For a single-drone "will it be blown away" check
use wind_test.py.

Usage:
    pip install mujoco numpy imageio imageio-ffmpeg
    python drone_flock_sim.py --video flock.mp4            # flock of 8 drones, 40 s video
    python drone_flock_sim.py --view                       # live MuJoCo window
    python drone_flock_sim.py --falcon --video falcon.mp4  # a "falcon" flies through the flock
    python drone_flock_sim.py --policy my_model.py:MyPolicy --video mine.mp4
    python drone_flock_sim.py --wind 6 --gust 3 --turb 1 --video wind.mp4   # 6 m/s wind with gusts
    python drone_flock_sim.py --drone x690 --wind 8 --gust 4 --turb 1.2 --yaw air --video x690.mp4
                            # long-endurance drone: 690 mm frame, 18" props, Li-ion 6S3P, 3.9 kg;
                            # the summary also gives power and flight time on the battery (motor bench data for a 5006-class motor with an 18x6.1 prop)

Motor model: thrust follows the command with a lag (X500 0.03 s, X690 0.07 s: the 18" prop is heavier).

Your own model: a class with __call__(obs) -> np.ndarray of shape (N, 2),
where obs has shape (N, OBS_DIM) and its columns are listed in OBS_NAMES. The first
PIGEON_DIM columns match the observation in pigeon_pairs.py, and the action
(act_acc_fwd, act_acc_left) matches its columns. So a model trained on pigeons
plugs in without changes. With --units normalized the observation and action
are converted to dimensionless units (like --normalize there).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

try:
    import mujoco
except ImportError:
    sys.exit("MuJoCo is required: pip install mujoco")

# ---------------------------------------------------------------- drone parameters
# X500: the earlier X500-class quadcopter. Sizes of a typical X500-class kit (wheelbase
# 500 mm, 1045 props, 215 mm landing gear); mass, thrust and prop torque are ESTIMATES,
# replace them with measurements of your own drone (--mass, --thrust-max).
# Motor order as in PX4 Quadrotor X: 1 front right, 2 rear left,
# 3 front left, 4 rear right; 1 and 2 spin counterclockwise.
_A = 0.5 / 2 / np.sqrt(2)                               # 0.177 m from center on each axis
_B = 0.69 / 2 / np.sqrt(2)                              # X690: 0.244 m
DRONES = {
    "x500": dict(
        title="X500 (X500-class, estimated parameters)",
        rotor_pos=np.array([[_A, -_A, .03], [-_A, _A, .03], [_A, _A, .03], [-_A, -_A, .03]]),
        yaw_coef=np.array([-.016, -.016, .016, .016]),   # yaw torque per 1 N of thrust, m (estimate)
        f_max=11.0,                                       # N per motor (estimate for a 2216-class 920 KV motor + 10x4.5 prop on 4S)
        start_z=0.24, mass=2.0, motor_tau=0.03),
    # X690: the second drone, reworked for long endurance: 690 mm wheelbase,
    # 5006-class 300 KV motors, 18x6.1 props, Li-ion 6S3P. Mass 3.90 kg, estimated from the 3D model;
    # thrust 25.7 N per motor: motor bench test 2996 g at 23.1 V, scaled to 21.6 V (mid-discharge);
    # prop torque 0.0218 N*m per 1 N of thrust, from the same test (0.21 N*m at 9.5 N, 0.63 N*m at 29.4 N).
    "x690": dict(
        title="X690 long-endurance (690 mm frame, 18\" props, Li-ion 6S3P)",
        rotor_pos=np.array([[_B, -_B, .044], [-_B, _B, .044], [_B, _B, .044], [-_B, -_B, .044]]),
        yaw_coef=np.array([-.0218, -.0218, .0218, .0218]),
        f_max=25.7, start_z=0.26, mass=3.80,           # + wheels 0.1 kg = 3.90 kg
        rotor_mass=0.20, prop_r=0.2286, battery=(1.355, (.10, .023, .037), -.0835),
        motor_tau=0.07, att_wn=8.0, tau_max=8.0, rotor_drag=0.30, grid=3.2, d_min=1.8, spacing=3.2,
        cda={"faired": (0.0368, 0.0473, 0.07), "bare": (0.0415, 0.0512, 0.06)},
        # motor bench data, 5006-class 300 KV motor + 18x6.1 prop: thrust, N -> motor electrical power, W
        power=[(6.17, 48), (7.77, 66), (9.50, 87), (11.40, 112), (13.40, 139), (15.42, 170), (17.43, 204),
               (19.42, 239), (21.42, 277), (25.68, 364), (29.39, 453)],
        battery_wh=324.0 * 0.85, avionics_w=28.0),
    # Skydio X2 from mujoco_menagerie/skydio_x2/x2.xml (Apache-2.0, (c) Skydio / Google DeepMind).
    "x2": dict(
        title="Skydio X2 (MuJoCo Menagerie)",
        rotor_pos=np.array([[-.14, -.18, .05], [-.14, .18, .05], [.14, .18, .08], [.14, -.18, .08]]),
        yaw_coef=np.array([-.0201, .0201, -.0201, .0201]),
        f_max=13.0, start_z=0.08, mass=1.325),
}
ASSET_FILES = ["X2_lowpoly.obj", "X2_lowpoly_texture_SpinningProps_1024.png"]
ASSET_URL = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/skydio_x2/assets/"
G = 9.81

# ---------------------------------------------------------------- wind
RHO = 1.2                                   # air density, kg/m^3
# Body Cd*S, m^2: (wind on the nose, from the side, from above). The first two are estimated from the 3D model,
# the third is a rough guess. "faired" is the second drone with fairings.
BODY_CDA = {"faired": (0.0310, 0.0394, 0.05), "bare": (0.0335, 0.0374, 0.04)}


class Wind:
    """World wind: mean + "1 - cos" gusts + turbulence (Ornstein-Uhlenbeck process).
    Turbulence is shared by the flock plus a small part of its own for each drone (they fly 2-3 m apart)."""

    def __init__(self, speed, direction_deg, gust, turb, n, rng, scale=25.0):
        self.dir = np.radians(direction_deg)
        self.mean = speed * np.array([np.cos(self.dir), np.sin(self.dir), 0.0])
        self.gust, self.sigma, self.L, self.rng = gust, turb, scale, rng
        self.common, self.local = np.zeros(3), np.zeros((n, 3))
        self.gusts, self.next_gust = [], 6.0 + rng.exponential(4.0)
        self.on = speed > 0 or gust > 0 or turb > 0

    def __call__(self, t, dt):
        """Wind at each drone, m/s, shape (n, 3)."""
        if not self.on:
            return np.zeros_like(self.local)
        rng = self.rng
        tau = self.L / max(float(np.linalg.norm(self.mean)), 2.0)        # turbulence correlation time
        a = np.exp(-dt / tau)
        b = np.sqrt(1 - a * a)
        sig = self.sigma * np.array([1.0, 1.0, 0.5])
        self.common = a * self.common + b * sig * rng.standard_normal(3)
        self.local = a * self.local + b * 0.3 * sig * rng.standard_normal(self.local.shape)
        if self.gust > 0 and t >= self.next_gust:
            dur = rng.uniform(1.5, 4.0)
            ang = self.dir + rng.normal(0, 0.6)                          # gusts mostly along the wind
            self.gusts.append((t, dur, self.gust * rng.uniform(0.6, 1.0) * np.array([np.cos(ang), np.sin(ang), 0.0])))
            self.next_gust = t + dur + rng.exponential(5.0)
        g = np.zeros(3)
        for t0, dur, vec in self.gusts:
            if t0 <= t <= t0 + dur:
                g += vec * 0.5 * (1 - np.cos(2 * np.pi * (t - t0) / dur))
        self.gusts = [x for x in self.gusts if t <= x[0] + x[1]]
        return self.mean + self.common + g + self.local

# ---------------------------------------------------------------- observation
K_DEFAULT = 7
PRED_CAP = 300.0


def obs_names(k: int) -> list[str]:
    nb = [f"nb{j + 1}_{q}" for j in range(k) for q in ("fwd", "left", "vfwd", "vleft", "dist", "valid")]
    return ["self_speed"] + nb + ["pred_present", "pred_dist", "alt", "vz", "pred_fwd", "pred_left"]


def pigeon_dim(k: int) -> int:
    return 1 + 6 * k + 2


def obs_units(k: int) -> np.ndarray:
    """Kind of each column: 'L' length, 'S' speed, '1' dimensionless."""
    u = ["S"] + ["L", "L", "S", "S", "L", "1"] * k + ["1", "L", "L", "S", "L", "L"]
    return np.array(u)


# ---------------------------------------------------------------- scene

def find_assets(asset_dir: Path) -> Path | None:
    if all((asset_dir / f).exists() for f in ASSET_FILES):
        return asset_dir
    try:
        asset_dir.mkdir(parents=True, exist_ok=True)
        for f in ASSET_FILES:
            if not (asset_dir / f).exists():
                print(f"Downloading the X2 model: {f}")
                urllib.request.urlretrieve(ASSET_URL + f, asset_dir / f)
        return asset_dir
    except Exception as e:  # noqa: BLE001
        print(f"X2 mesh unavailable ({e}); drawing drones with simple shapes.")
        return None


def gear_xml(i: int, gear: str, cf: str) -> str:
    """Landing gear: 'skids' straight skids; 'skis' skis with curved tips;
    'skis_wheels' skis and 4 inflatable 70 mm wheels; the wheels sit 2 cm below the skis and touch first."""
    out = []
    for k, sy in enumerate((.1, -.1)):
        out.append(f'<geom class="visual" type="cylinder" fromto="0 {sy} -.013 0 {sy} -.215" size=".008" rgba="{cf}"/>')
        if gear == "skids":
            segs = [(-.13, -.215, .13, -.215)]
        else:   # straight part + two bent segments at each end
            segs = [(-.10, -.215, .10, -.215), (.10, -.215, .14, -.205), (.14, -.205, .165, -.18),
                    (-.10, -.215, -.14, -.205), (-.14, -.205, -.165, -.18)]
        for x1, z1, x2, z2 in segs:
            ft = f'fromto="{x1} {sy} {z1} {x2} {sy} {z2}"'
            out.append(f'<geom class="visual" type="capsule" {ft} size=".005" rgba="{cf}"/>'
                       f'<geom class="collision" type="capsule" {ft} size=".005"/>')
        if gear == "skis_wheels":
            yw = sy + (.025 if sy > 0 else -.025)
            for j, xw in enumerate((.07, -.07)):
                out.append(
                    f'<geom class="visual" type="cylinder" fromto="{xw} {sy} -.215 {xw} {yw} -.205" size=".004" rgba=".4 .4 .42 1"/>'
                    f'<body name="d{i}_wheel{2 * k + j}" pos="{xw} {yw} -.205">'
                    f'<joint type="hinge" axis="0 1 0" damping=".0002"/>'
                    f'<geom type="cylinder" size=".035 .0125" zaxis="0 1 0" mass=".025" rgba=".08 .08 .08 1" '
                    f'solref=".03 .5" friction="1 .005 .001"/>'
                    f'<geom class="visual" type="cylinder" size=".018 .0135" zaxis="0 1 0" rgba=".7 .7 .72 1"/>'
                    f'</body>')
    return "".join(out)


def x500_body(i: int, pos, rgb, spec: dict, mass: float, gear: str = "skis_wheels") -> str:
    """An X500 class quadcopter from simple shapes: carbon plates, tube arms,
    motors, 10" props, 215 mm landing gear, battery below, GPS on a mast (GPS color = drone number)."""
    rp = spec["rotor_pos"]
    hub = max(mass - 4 * 0.12 - 0.5, 0.3)          # frame, Pixhawk, GPS, gear; 0.12 kg per motor with arm; 0.5 kg battery
    cf = ".13 .13 .14 1"
    r, g, b = rgb
    arms = "".join(f'<geom class="visual" type="cylinder" fromto="0 0 0 {p[0]:.4f} {p[1]:.4f} 0" size=".008" rgba="{cf}"/>'
                   for p in rp)
    motors = "".join(f'<geom class="visual" type="cylinder" size=".014 .0125" pos="{p[0]:.4f} {p[1]:.4f} .0125" '
                     f'rgba=".55 .56 .6 1"/>' for p in rp)
    props = "".join(f'<geom class="visual" type="cylinder" size=".127 .0015" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}" '
                    f'rgba=".85 .87 .9 .35"/>' for p in rp)
    rotors = "".join(f'<geom name="d{i}_rotor{j + 1}" class="rotor" size=".127 .127 .008" '
                     f'pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}" mass=".12"/>' for j, p in enumerate(rp))
    gear = gear_xml(i, gear, cf)
    sites = "".join(f'<site name="d{i}_thrust{j + 1}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}"/>' for j, p in enumerate(rp))
    x, y, z = pos
    return f"""
    <body name="d{i}" pos="{x:.3f} {y:.3f} {z:.3f}" childclass="uav">
      <freejoint name="d{i}_free"/>
      <geom class="visual" type="box" size=".072 .072 .001" pos="0 0 .013" rgba="{cf}"/>
      <geom class="visual" type="box" size=".072 .072 .001" pos="0 0 -.013" rgba="{cf}"/>
      <geom class="visual" type="box" size=".04 .026 .007" pos="0 0 .021" rgba=".22 .22 .25 1"/>
      <geom class="visual" type="box" size=".07 .024 .018" pos="0 0 -.05" rgba=".16 .28 .5 1"/>
      <geom class="visual" type="cylinder" fromto="-.05 0 .014 -.05 0 .11" size=".004" rgba="{cf}"/>
      <geom class="visual" type="cylinder" size=".03 .007" pos="-.05 0 .117" rgba="{r} {g} {b} 1"/>
      {arms}{motors}{props}{gear}
      <geom class="collision" size=".072 .072 .014" mass="{hub:.3f}"/>
      <geom class="collision" size=".07 .024 .018" pos="0 0 -.05" mass=".5"/>
      {rotors}
      {sites}
    </body>"""



def x690_body(i: int, pos, rgb, spec: dict, mass: float) -> str:
    """The long-endurance drone from simple shapes: ellipsoid body 280x206x134 mm, arm fairings to the pods,
    55.6 mm motors, 18" props, Li-ion battery pod below, legs at y = +/-58 mm with skis and wheels,
    GPS dome on a mast (dome color = drone number). Masses: body and everything inside, 4 arm ends
    (motor, prop, mount, pod, half an arm fairing), battery."""
    rp = spec["rotor_pos"]
    rm, pr = spec["rotor_mass"], spec["prop_r"]
    bm, bsz, bz = spec["battery"]
    wheels = 4 * 0.025
    hub = max(mass - 4 * rm - bm, 0.3)
    wh, cf = ".92 .93 .95 1", ".13 .13 .14 1"
    r, g, b = rgb
    arms = "".join(f'<geom class="visual" type="capsule" fromto="{.12 * np.sign(p[0]):.3f} {.12 * np.sign(p[1]):.3f} 0 '
                   f'{p[0] * .93:.4f} {p[1] * .93:.4f} 0" size=".013" rgba="{wh}"/>' for p in rp)
    pods = "".join(f'<geom class="visual" type="ellipsoid" size=".045 .03 .02" pos="{p[0]:.4f} {p[1]:.4f} -.008" '
                   f'euler="0 0 {np.degrees(np.arctan2(p[1], p[0])):.1f}" rgba="{wh}"/>' for p in rp)
    motors = "".join(f'<geom class="visual" type="cylinder" size=".028 .015" pos="{p[0]:.4f} {p[1]:.4f} .027" '
                     f'rgba=".62 .63 .67 1"/>' for p in rp)
    props = "".join(f'<geom class="visual" type="cylinder" size="{pr} .0015" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}" '
                    f'rgba=".85 .87 .9 .3"/>' for p in rp)
    rotors = "".join(f'<geom name="d{i}_rotor{j + 1}" class="rotor" size="{pr} {pr} .01" '
                     f'pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}" mass="{rm}"/>' for j, p in enumerate(rp))
    sites = "".join(f'<site name="d{i}_thrust{j + 1}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.3f}"/>' for j, p in enumerate(rp))
    gear = []
    for k, sy in enumerate((.058, -.058)):
        gear.append(f'<geom class="visual" type="capsule" fromto="0 {sy} -.04 0 {sy} -.215" size=".027" rgba="{wh}"/>')
        for x1, z1, x2, z2 in [(-.10, -.228, .10, -.228), (.10, -.228, .13, -.22), (.13, -.22, .15, -.20),
                               (-.10, -.228, -.13, -.22), (-.13, -.22, -.15, -.20)]:
            ft = f'fromto="{x1} {sy} {z1} {x2} {sy} {z2}"'
            gear.append(f'<geom class="visual" type="capsule" {ft} size=".005" rgba="{cf}"/>'
                        f'<geom class="collision" type="capsule" {ft} size=".005"/>')
        yw = sy + (.024 if sy > 0 else -.024)
        for j, xw in enumerate((.07, -.07)):
            gear.append(f'<body name="d{i}_wheel{2 * k + j}" pos="{xw} {yw} -.221">'
                        f'<joint type="hinge" axis="0 1 0" damping=".0002"/>'
                        f'<geom type="cylinder" size=".032 .0125" zaxis="0 1 0" mass=".025" rgba=".08 .08 .08 1" '
                        f'solref=".03 .5" friction="1 .005 .001"/>'
                        f'<geom class="visual" type="cylinder" size=".016 .0135" zaxis="0 1 0" rgba=".7 .7 .72 1"/>'
                        f'</body>')
    x, y, z = pos
    return f"""
    <body name="d{i}" pos="{x:.3f} {y:.3f} {z:.3f}" childclass="uav">
      <freejoint name="d{i}_free"/>
      <geom class="visual" type="ellipsoid" size=".14 .103 .067" pos="0 0 .005" rgba="{wh}"/>
      <geom class="visual" type="box" size="{bsz[0] + .012} {bsz[1] + .006} {bsz[2] * .7}" pos="0 0 {bz - .012:.3f}" rgba="{wh}"/>
      <geom class="visual" type="cylinder" fromto="-.058 0 .06 -.058 0 .15" size=".012" rgba="{wh}"/>
      <geom class="visual" type="ellipsoid" size=".044 .037 .028" pos="-.058 0 .153" rgba="{r} {g} {b} 1"/>
      {arms}{pods}{motors}{props}{"".join(gear)}
      <geom class="collision" size=".14 .1 .05" mass="{hub:.3f}"/>
      <geom class="collision" size="{bsz[0]} {bsz[1]} {bsz[2]}" pos="0 0 {bz}" mass="{bm}"/>
      {rotors}
      {sites}
    </body>"""


def power_summary(sim) -> dict:
    """Mean motor power during the flock flight and flight time on the battery (when the drone has power test data)."""
    sp = sim.spec
    if "power" not in sp or sim.t_energy <= 0:
        return {}
    p_mot = float(sim.energy_j.mean() / sim.t_energy)
    p_tot = p_mot + sp["avionics_w"]
    hover = sim.mass * G / 4
    tab = np.array(sp["power"])
    p_hover = 4 * float(np.interp(hover, tab[:, 0], tab[:, 1])) + sp["avionics_w"]
    return {"power_mean_w": round(p_tot, 1), "power_hover_w": round(p_hover, 1),
            "endurance_min": round(sp["battery_wh"] / p_tot * 60, 1),
            "endurance_hover_min": round(sp["battery_wh"] / p_hover * 60, 1)}


def build_xml(n: int, starts: np.ndarray, kind: str, spec: dict, mass: float, f_max: float,
              assets: Path | None, falcon: bool, w: int, h: int, gear: str = "skis_wheels") -> str:
    colors = [(0.95, 0.35, 0.25), (0.25, 0.6, 0.95), (0.3, 0.85, 0.4), (0.95, 0.8, 0.2),
              (0.75, 0.4, 0.9), (0.2, 0.85, 0.85), (0.95, 0.55, 0.75), (0.6, 0.6, 0.6)]
    rotor_pos, yaw_coef = spec["rotor_pos"], spec["yaw_coef"]
    asset_xml = ""
    if kind == "x2" and assets is not None:
        asset_xml = f"""
    <texture name="x2tex" type="2d" file="{(assets / ASSET_FILES[1]).as_posix()}"/>
    <material name="x2mat" texture="x2tex"/>
    <mesh name="x2mesh" file="{(assets / ASSET_FILES[0]).as_posix()}" scale="0.01 0.01 0.01"/>"""
    bodies, acts = [], []
    for i in range(n):
        x, y, z = starts[i]
        r, g, b = colors[i % len(colors)]
        for j in range(4):
            acts.append(f'<motor class="uav" name="d{i}_m{j + 1}" site="d{i}_thrust{j + 1}" '
                        f'gear="0 0 1 0 0 {yaw_coef[j]}"/>')
        if kind == "x500":
            bodies.append(x500_body(i, (x, y, z), (r, g, b), spec, mass, gear))
            continue
        if kind == "x690":
            bodies.append(x690_body(i, (x, y, z), (r, g, b), spec, mass))
            continue
        if assets is not None:
            visual = '<geom class="visual" type="mesh" mesh="x2mesh" material="x2mat" quat="0 0 1 1"/>'
        else:
            visual = ('<geom class="visual" type="box" size=".09 .05 .03" pos="0 0 .04" rgba=".2 .2 .22 1"/>'
                      + "".join(f'<geom class="visual" type="cylinder" size=".12 .004" pos="{p[0]} {p[1]} {p[2] + .01}" '
                                f'rgba=".7 .7 .75 .5"/>' for p in rotor_pos))
        rotors = "".join(f'<geom name="d{i}_rotor{j + 1}" class="rotor" pos="{p[0]} {p[1]} {p[2]}" mass=".25"/>'
                         for j, p in enumerate(rotor_pos))
        sites = "".join(f'<site name="d{i}_thrust{j + 1}" pos="{p[0]} {p[1]} {p[2]}"/>' for j, p in enumerate(rotor_pos))
        bodies.append(f"""
    <body name="d{i}" pos="{x:.3f} {y:.3f} {z:.3f}" childclass="uav">
      <freejoint name="d{i}_free"/>
      {visual}
      <geom class="visual" type="sphere" size=".045" pos="0 0 .12" rgba="{r} {g} {b} 1"/>
      <geom class="collision" size=".06 .027 .02" pos=".04 0 .02"/>
      <geom class="collision" size=".06 .027 .02" pos=".04 0 .06"/>
      <geom class="collision" size=".05 .027 .02" pos="-.07 0 .065"/>
      {rotors}
      <geom class="visual" type="ellipsoid" size=".16 .04 .02" pos="0 0 .02" mass=".325" rgba="0 0 0 0"/>
      {sites}
    </body>""")
    falcon_xml = ""
    if falcon:
        falcon_xml = """
    <body name="falcon" mocap="true" pos="0 -60 4">
      <geom type="ellipsoid" size=".35 .18 .15" rgba=".75 .1 .1 1" contype="0" conaffinity="0"/>
      <geom type="box" size=".08 .7 .02" rgba=".55 .08 .08 1" contype="0" conaffinity="0"/>
    </body>"""
    return f"""<mujoco model="drone flock">
  <compiler autolimits="true"/>
  <option timestep="0.005" density="1.225" viscosity="1.8e-5" integrator="implicitfast"/>
  <visual>
    <global offwidth="{w}" offheight="{h}" azimuth="-30" elevation="-25"/>
    <headlight diffuse=".6 .6 .6" ambient=".35 .35 .35" specular="0 0 0"/>
    <rgba haze=".15 .25 .35 1"/>
    <map znear=".05" zfar="200" shadowclip="40" shadowscale=".6"/>
    <quality shadowsize="8192"/>
  </visual>
  <default>
    <default class="uav">
      <geom mass="0"/>
      <motor ctrlrange="0 {f_max}"/>
      <default class="visual"><geom group="2" contype="0" conaffinity="0"/></default>
      <default class="collision">
        <geom group="3" type="box"/>
        <default class="rotor"><geom type="ellipsoid" size=".13 .13 .01"/></default>
      </default>
      <site group="5"/>
    </default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".35 .55 .8" rgb2=".05 .08 .15" width="512" height="3072"/>
    <texture name="ground" type="2d" builtin="checker" mark="edge" rgb1=".22 .3 .25" rgb2=".18 .25 .2"
             markrgb=".6 .7 .6" width="300" height="300"/>
    <material name="ground" texture="ground" texuniform="true" texrepeat="2 2" reflectance=".05"/>{asset_xml}
  </asset>
  <worldbody>
    <light pos="0 0 40" dir=".3 .2 -1" directional="true" diffuse=".7 .7 .7"/>
    <geom name="floor" type="plane" size="80 80 .1" material="ground"/>{''.join(bodies)}{falcon_xml}
  </worldbody>
  <actuator>{''.join(acts)}</actuator>
</mujoco>"""


# ---------------------------------------------------------------- built-in policy

class BirdRules:
    """Bird flock rules (Reynolds + alignment with neighbors), they use obs only."""

    def __init__(self, k: int, spacing: float = 2.5, cruise: float = 3.0, noise: float = 0.4,
                 k_sep: float = 2.5, k_ali: float = 0.9, k_coh: float = 0.35, k_speed: float = 0.8,
                 escape_radius: float = 14.0, k_escape: float = 6.0, seed: int = 0):
        self.k, self.spacing, self.cruise, self.noise = k, spacing, cruise, noise
        self.k_sep, self.k_ali, self.k_coh, self.k_speed = k_sep, k_ali, k_coh, k_speed
        self.escape_radius, self.k_escape = escape_radius, k_escape
        self.rng = np.random.default_rng(seed)
        self.names = obs_names(k)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n, k = len(obs), self.k
        nb = obs[:, 1:1 + 6 * k].reshape(n, k, 6)
        fwd, left, vf, vl, dist, valid = (nb[..., j] for j in range(6))
        rel = np.stack([fwd, left], -1)                       # (n, k, 2)
        relv = np.stack([vf, vl], -1)
        m = valid[..., None]
        cnt = np.maximum(valid.sum(1, keepdims=True), 1)
        d = np.maximum(dist, 1e-3)[..., None]
        close = (dist < self.spacing)[..., None] * m
        sep = -(rel / d * (self.spacing - d) / self.spacing * close).sum(1)
        ali = (relv * m).sum(1) / cnt
        far = (dist > self.spacing)[..., None] * m
        coh = (rel * far).sum(1) / cnt
        acc = self.k_sep * sep + self.k_ali * ali + self.k_coh * coh
        acc[:, 0] += self.k_speed * (self.cruise - obs[:, 0])
        acc += self.rng.normal(0, self.noise, acc.shape)
        # escape from the predator: move away from it
        i = {nm: j for j, nm in enumerate(self.names)}
        pd = obs[:, i["pred_dist"]]
        danger = (obs[:, i["pred_present"]] > .5) & (pd < self.escape_radius)
        if danger.any():
            p = np.stack([obs[:, i["pred_fwd"]], obs[:, i["pred_left"]]], -1)
            pu = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-3)
            w = ((self.escape_radius - pd) / self.escape_radius * danger)[:, None]
            acc -= self.k_escape * w * pu
        return acc


def load_policy(spec: str, k: int):
    path, _, cls = spec.partition(":")
    if not cls:
        sys.exit("--policy expects file.py:ClassName")
    s = importlib.util.spec_from_file_location("user_policy", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    P = getattr(mod, cls)
    try:
        return P(obs_names(k))
    except TypeError:
        return P()


# ---------------------------------------------------------------- simulation

class FlockSim:
    def __init__(self, args):
        self.a = args
        n, rng = args.n, np.random.default_rng(args.seed)
        self.rng = rng
        side = int(np.ceil(np.sqrt(n)))
        self.spec = spec = DRONES[args.drone]
        if getattr(args, "d_min", None) is None:
            args.d_min = spec.get("d_min", 1.3 if args.drone == "x500" else 1.0)
        if getattr(args, "spacing", None) is None:
            args.spacing = spec.get("spacing", 2.5)
        self.f_max = args.thrust_max or spec["f_max"]
        mass = args.mass or spec["mass"]
        grid = spec.get("grid", 2.0 if args.drone == "x2" else 2.5)
        starts = np.array([[(i % side - (side - 1) / 2) * grid, (i // side - (side - 1) / 2) * grid, spec["start_z"]]
                           for i in range(n)])
        assets = find_assets(Path(args.assets)) if (args.drone == "x2" and not args.no_mesh) else None
        self.model = mujoco.MjModel.from_xml_string(build_xml(n, starts, args.drone, spec, mass, self.f_max, assets,
                                                              args.falcon, args.width, args.height,
                                                              getattr(args, "gear", "skis_wheels")))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.bid = np.array([m.body(f"d{i}").id for i in range(n)])
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"d{i}_free").id] for i in range(n)])
        self.vadr = np.array([m.jnt_dofadr[m.joint(f"d{i}_free").id] for i in range(n)])
        self.aid = np.array([[m.actuator(f"d{i}_m{j + 1}").id for j in range(4)] for i in range(n)])
        self.mass = float(m.body_subtreemass[self.bid[0]])
        # inertia in body axes (MuJoCo principal axes may be rotated)
        Ri = np.zeros(9)
        mujoco.mju_quat2Mat(Ri, m.body_iquat[self.bid[0]])
        Ri = Ri.reshape(3, 3)
        J = np.diag(Ri @ np.diag(m.body_inertia[self.bid[0]]) @ Ri.T).copy()
        com = m.body_ipos[self.bid[0]].copy()
        wa = spec.get("att_wn", 12.0)               # big props change thrust more slowly, so a softer loop
        wn = np.array([wa, wa, 3.0])              # roll and pitch are fast, yaw is slow:
        zeta = 0.85                                 # a quadcopter has little authority around the vertical axis
        self.kR, self.kW = J * wn ** 2, J * 2 * zeta * wn
        self.yaw_ref = None
        r = spec["rotor_pos"] - com
        A = np.vstack([np.ones(4), r[:, 1], -r[:, 0], spec["yaw_coef"]])
        self.mix = np.linalg.inv(A)
        self.yaw_max = 0.6 * float(np.abs(spec["yaw_coef"]).max()) * 2 * self.f_max * 0.5
        self.falcon_id = m.body("falcon").mocapid[0] if args.falcon else None
        self.k = args.k
        self.names = obs_names(self.k)
        self.units = obs_units(self.k)
        self.policy = load_policy(args.policy, self.k) if args.policy else BirdRules(self.k, args.spacing, args.cruise, seed=args.seed)
        self.pol_acc = np.zeros((n, 2))
        self.rand_dir = rng.uniform(0, 2 * np.pi, n)
        self.log_obs, self.log_act, self.log_t = [], [], []
        self.metrics = []
        self.crashed = np.zeros(n, bool)
        wdir = args.wind_dir if args.wind_dir is not None else float(rng.uniform(0, 360))
        self.wind = Wind(args.wind, wdir, args.gust, args.turb, n, rng)
        self.wind_dir = wdir
        self.cda = spec.get("cda", BODY_CDA)[args.body]
        if args.rotor_drag is None:
            args.rotor_drag = spec.get("rotor_drag", 0.25)
        self.motor_tau = spec.get("motor_tau", 0.0)    # motor and prop thrust lag, s
        self.f_act = np.zeros((n, 4))
        self.energy_j = np.zeros(n)                    # battery energy spent on the motors, J (if power is known)
        self.t_energy = 0.0
        self.W = np.zeros((n, 3))
        self.d_hat = np.zeros((n, 3))           # disturbance (wind) estimate, m/s^2, like the PX4 velocity integrator
        self.T_last = np.zeros(n)
        self.b3_last = np.tile([0, 0, 1.0], (n, 1))
        self.v_prev = None
        self.tilt_log, self.sat_log = [], []

    # --- state
    def state(self):
        d = self.data
        p = d.xpos[self.bid].copy()
        R = d.xmat[self.bid].reshape(-1, 3, 3).copy()
        v = np.stack([d.qvel[a:a + 3] for a in self.vadr])
        w = np.stack([d.qvel[a + 3:a + 6] for a in self.vadr])   # in body axes
        return p, v, R, w

    @staticmethod
    def heading(v, R):
        vh = v[:, :2]
        sp = np.linalg.norm(vh, axis=1)
        body = R[:, :2, 0] / np.maximum(np.linalg.norm(R[:, :2, 0], axis=1, keepdims=True), 1e-6)
        u = np.where((sp > 0.4)[:, None], vh / np.maximum(sp, 1e-6)[:, None], body)
        return u, sp

    def falcon_pos(self, t):
        if self.falcon_id is None:
            return None
        return self.data.mocap_pos[self.falcon_id].copy()

    def observe(self, p, v, u, sp, t):
        n, k = len(p), self.k
        obs = np.zeros((n, len(self.names)))
        obs[:, 0] = sp
        fp = self.falcon_pos(t)
        for i in range(n):
            ux, uy = u[i]
            rel = p[:, :2] - p[i, :2]
            dist = np.linalg.norm(rel, axis=1)
            dist[i] = np.inf
            order = np.argsort(dist)[:k]
            order = order[np.isfinite(dist[order]) & (dist[order] < self.a.max_range)]
            rv = v[order, :2] - v[i, :2]
            r = rel[order]
            f, l = r[:, 0] * ux + r[:, 1] * uy, ux * r[:, 1] - uy * r[:, 0]
            vf, vl = rv[:, 0] * ux + rv[:, 1] * uy, ux * rv[:, 1] - uy * rv[:, 0]
            block = np.zeros((k, 6))
            block[:len(order)] = np.stack([f, l, vf, vl, dist[order], np.ones(len(order))], -1)
            obs[i, 1:1 + 6 * k] = block.ravel()
            base = 1 + 6 * k
            obs[i, base + 2] = p[i, 2]
            obs[i, base + 3] = v[i, 2]
            if fp is not None:
                rp = fp - p[i]
                dd = float(np.linalg.norm(rp))
                obs[i, base] = 1.0
                obs[i, base + 1] = min(dd, PRED_CAP)
                obs[i, base + 4] = rp[0] * ux + rp[1] * uy
                obs[i, base + 5] = ux * rp[1] - uy * rp[0]
            else:
                obs[i, base + 1] = PRED_CAP
        return obs

    def to_policy_units(self, obs):
        if self.a.units != "normalized":
            return obs
        L, S = self.a.spacing, self.a.cruise
        scale = np.where(self.units == "L", L, np.where(self.units == "S", S, 1.0))
        return obs / scale

    def from_policy_units(self, acc):
        if self.a.units != "normalized":
            return acc
        return acc * self.a.cruise ** 2 / self.a.spacing

    # --- safety layer + wanted acceleration in the world frame
    def desired_acc(self, p, v, u, t):
        a = self.a
        n = len(p)
        acc = np.zeros((n, 3))
        t_up, t_scatter, t_flock = 1.0, 4.0, 6.0
        # altitude: smooth takeoff
        z_ref = a.alt * np.clip((t - t_up) / 3.0, 0, 1)
        acc[:, 2] = 2.5 * (z_ref - p[:, 2]) - 2.0 * v[:, 2]
        if t < t_scatter:
            acc[:, :2] = -1.5 * v[:, :2]
        elif t < t_flock:     # scatter in random directions: the flock starts from disorder
            target = 2.5 * np.stack([np.cos(self.rand_dir), np.sin(self.rand_dir)], -1)
            acc[:, :2] = 1.5 * (target - v[:, :2])
        else:                 # policy: acceleration in the frame of motion -> world
            left = np.stack([-u[:, 1], u[:, 0]], -1)
            acc[:, :2] = self.pol_acc[:, :1] * u + self.pol_acc[:, 1:2] * left
        if t >= t_scatter:
            # fence
            r = np.linalg.norm(p[:, :2], axis=1)
            out = np.maximum(r - a.fence, 0)
            acc[:, :2] -= (1.2 * out / np.maximum(r, 1e-6))[:, None] * p[:, :2]
            # speed limit
            sp = np.linalg.norm(v[:, :2], axis=1)
            over = np.maximum(sp - a.vmax, 0)
            acc[:, :2] -= (2.0 * over / np.maximum(sp, 1e-6))[:, None] * v[:, :2]
        # no closer than d_min to each other (in 3D)
        diff = p[:, None, :] - p[None, :, :]
        dd = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6) + np.eye(n) * 1e9
        nrm = diff / dd[..., None]
        zone = 2.0 * a.d_min
        w_near = np.clip((zone - dd) / (zone - a.d_min), 0, 1)        # 0 at 2*d_min, 1 at d_min and closer
        closing = np.maximum(-np.einsum("ijk,ijk->ij", v[:, None, :] - v[None, :, :], nrm), 0)
        acc += (w_near[..., None] * (6.0 * closing[..., None] + 6.0 * w_near[..., None]) * nrm).sum(1)
        # horizontal acceleration limit
        ah = np.linalg.norm(acc[:, :2], axis=1, keepdims=True)
        acc[:, :2] *= np.minimum(1.0, a.amax / np.maximum(ah, 1e-6))
        return acc

    # --- flight controller (geometric, a simplified PX4 cascade)
    def motors(self, acc, v, R, w, u, t):
        n = len(acc)
        if t < 1.0:
            return np.zeros((n, 4))
        F = self.mass * (acc + np.array([0, 0, G]))
        if self.a.wind_comp:
            F -= self.mass * self.d_hat                      # wind compensation, like the PX4 integrator
        F[:, 2] = np.maximum(F[:, 2], 0.3 * self.mass * G)
        hmax = F[:, 2] * np.tan(np.radians(self.a.tilt_max))
        hn = np.linalg.norm(F[:, :2], axis=1)
        F[:, :2] *= np.minimum(1.0, hmax / np.maximum(hn, 1e-6))[:, None]
        b3 = F / np.linalg.norm(F, axis=1, keepdims=True)
        # heading turns smoothly toward the direction of flight, no faster than 90 deg/s;
        # with --yaw air the nose turns into the oncoming air, like a bird in the wind
        target = np.arctan2(u[:, 1], u[:, 0])
        if self.a.yaw == "air":
            va = v - self.W
            fast = np.linalg.norm(va[:, :2], axis=1) > 1.0
            target = np.where(fast, np.arctan2(va[:, 1], va[:, 0]), target)
        if self.yaw_ref is None:
            self.yaw_ref = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        err = (target - self.yaw_ref + np.pi) % (2 * np.pi) - np.pi
        self.yaw_ref = self.yaw_ref + np.clip(err, -np.radians(90) * self.model.opt.timestep,
                                              np.radians(90) * self.model.opt.timestep)
        yaw = self.yaw_ref
        b1c = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(n)], -1)
        b2 = np.cross(b3, b1c)
        b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
        b1 = np.cross(b2, b3)
        Rd = np.stack([b1, b2, b3], -1)
        T = np.einsum("ij,ij->i", F, R[:, :, 2])
        E = np.einsum("nji,njk->nik", Rd, R) - np.einsum("nji,njk->nik", R, Rd)
        eR = 0.5 * np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
        tau = -self.kR * eR - self.kW * w
        tm = self.spec.get("tau_max", 2.5)
        tau[:, :2] = np.clip(tau[:, :2], -tm, tm)
        tau[:, 2] = np.clip(tau[:, 2], -self.yaw_max, self.yaw_max)
        T = np.clip(T, 0, 4 * self.f_max * 0.9)
        f = (self.mix @ np.c_[T, tau].T).T
        # like the PX4 mixer: when thrust runs short, give up yaw first, not roll and altitude
        bad = (f.min(1) < 0) | (f.max(1) > self.f_max)
        if bad.any():
            tau2 = tau.copy()
            tau2[bad, 2] = 0.0
            f[bad] = (self.mix @ np.c_[T, tau2].T).T[bad]
        return np.clip(f, 0, self.f_max)

    def aero_force(self, v, R):
        """Wind force on each drone in the world frame, N: body drag (quadratic, Cd*S depends on where
        the wind comes from in drone axes) + rotor drag (linear in airspeed in the rotor plane
        and proportional to thrust; the coefficient is an estimate from quadcopter measurements, --rotor-drag)."""
        vr = self.W - v                                       # air relative to the drone
        vb = np.einsum("nji,nj->ni", R, vr)                   # in drone axes
        h = np.linalg.norm(vb[:, :2], axis=1)
        c2 = np.where(h > 1e-6, (vb[:, 0] / np.maximum(h, 1e-6)) ** 2, 1.0)
        cda_h = self.cda[0] * c2 + self.cda[1] * (1 - c2)
        Fb = np.zeros_like(vb)
        Fb[:, :2] = 0.5 * RHO * (h * cda_h)[:, None] * vb[:, :2]
        Fb[:, 2] = 0.5 * RHO * np.abs(vb[:, 2]) * self.cda[2] * vb[:, 2]
        F = np.einsum("nij,nj->ni", R, Fb)
        b3 = R[:, :, 2]
        vp = vr - np.einsum("ni,ni->n", vr, b3)[:, None] * b3
        F += self.a.rotor_drag * (self.T_last / G)[:, None] * vp
        return F

    def update_wind_estimate(self, v, dt, t):
        """Disturbance estimate: measured acceleration minus what thrust alone would give."""
        if self.v_prev is None or t < 2.0:
            self.v_prev = v.copy()
            return
        a_meas = (v - self.v_prev) / dt
        a_model = (self.T_last / self.mass)[:, None] * self.b3_last - np.array([0, 0, G])
        k = dt / 0.4
        self.d_hat += k * (a_meas - a_model - self.d_hat)
        n = np.linalg.norm(self.d_hat, axis=1, keepdims=True)
        self.d_hat *= np.minimum(1.0, 8.0 / np.maximum(n, 1e-6))
        self.v_prev = v.copy()

    def move_falcon(self, t):
        """A "falcon" comes in from the side, chases the flock center for 8 seconds, then flies off."""
        if self.falcon_id is None:
            return
        t0, speed, chase = self.a.falcon_time, 7.0, 8.0
        dt = self.model.opt.timestep
        if not hasattr(self, "_fal"):
            self._fal = None
        p = self.data.xpos[self.bid]
        if t >= t0 and self._fal is None:
            c = p.mean(0)
            vm = np.stack([self.data.qvel[a:a + 3] for a in self.vadr]).mean(0)
            side = np.array([-vm[1], vm[0], 0.0])
            side = side / max(np.linalg.norm(side), 1e-6)
            start = c + 25 * side + np.array([0, 0, 1.0])
            self._fal = [start, -side]
        if self._fal is None:
            self.data.mocap_pos[self.falcon_id] = [0, -70, 4]
            return
        pos, dirv = self._fal
        if t < t0 + chase:
            want = p.mean(0) + np.array([0, 0, 0.5]) - pos
            want /= max(np.linalg.norm(want), 1e-6)
            turn = np.radians(60) * dt                    # the falcon cannot turn instantly
            dirv = dirv + np.clip(want - dirv, -turn, turn)
            dirv /= np.linalg.norm(dirv)
        pos = pos + dirv * speed * dt
        self._fal = [pos, dirv]
        self.data.mocap_pos[self.falcon_id] = pos
        yaw = np.arctan2(dirv[1], dirv[0])
        self.data.mocap_quat[self.falcon_id] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def record_metrics(self, p, v, u, sp, t):
        n = len(p)
        pol = float(np.linalg.norm(u.mean(0)))
        dd = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(n) * 1e9
        tl = self.tilt_log[-1] if self.tilt_log else np.zeros(n)
        self.metrics.append({"t": round(t, 2), "polarization": round(pol, 3),
                             "nn_dist": round(float(dd.min(1).mean()), 3), "min_dist": round(float(dd.min()), 3),
                             "speed": round(float(sp.mean()), 3), "alt": round(float(p[:, 2].mean()), 3),
                             "wind": round(float(np.linalg.norm(self.W[:, :2], axis=1).mean()), 2),
                             "tilt_mean": round(float(tl.mean()), 1), "tilt_max": round(float(tl.max()), 1),
                             "drift_m": round(float(np.linalg.norm(p[:, :2].mean(0))), 2)})

    def run(self, on_frame=None, realtime_sync=None):
        a, m, d = self.a, self.model, self.data
        dt = m.opt.timestep
        steps = int(a.duration / dt)
        pol_every = max(1, int(round(a.policy_dt / dt)))
        frame_every = max(1, int(round(1.0 / (a.fps * dt))))
        for s in range(steps):
            t = s * dt
            self.move_falcon(t)
            p, v, R, w = self.state()
            u, sp = self.heading(v, R)
            self.W = self.wind(t, dt)
            self.update_wind_estimate(v, dt, t)
            if self.wind.on and t >= 1.0:
                d.xfrc_applied[self.bid, :3] = self.aero_force(v, R)
            if s % pol_every == 0:
                obs = self.observe(p, v, u, sp, t)
                if t >= 6.0:
                    act = np.asarray(self.policy(self.to_policy_units(obs)), dtype=float).reshape(len(p), 2)
                    self.pol_acc = self.from_policy_units(act)
                    if a.log:
                        self.log_obs.append(obs.astype(np.float32))
                        self.log_act.append(self.pol_acc.astype(np.float32))
                        self.log_t.append(t)
                    self.record_metrics(p, v, u, sp, t)
                if t > 4.0:
                    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
                    self.crashed |= (p[:, 2] < 0.3) | (tilt > 75)
                    self.tilt_log.append(tilt)
            acc = self.desired_acc(p, v, u, t)
            f = self.motors(acc, v, R, w, u, t)
            if self.motor_tau > 0:                    # thrust follows the command with a lag (prop inertia)
                self.f_act += (dt / self.motor_tau) * (f - self.f_act)
                f = self.f_act.copy()
            d.ctrl[self.aid.ravel()] = f.ravel()
            self.T_last = f.sum(1)
            if "power" in self.spec and t >= 6.0:
                tab = np.array(self.spec["power"])
                pw = np.interp(f, tab[:, 0], tab[:, 1], left=0.0)
                low = f < tab[0, 0]                    # below the table: P ~ T^1.5
                pw[low] = tab[0, 1] * (f[low] / tab[0, 0]) ** 1.5
                self.energy_j += pw.sum(1) * dt
                self.t_energy += dt
            self.b3_last = R[:, :, 2].copy()
            if t > 4.0 and s % pol_every == 0:
                self.sat_log.append(float((f >= 0.98 * self.f_max).mean()))
            mujoco.mj_step(m, d)
            if on_frame is not None and s % frame_every == 0:
                on_frame(t)
            if realtime_sync is not None and not realtime_sync(t):
                break


# ---------------------------------------------------------------- output

FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial Unicode.ttf"]
FONT_BOLD = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]


def load_font(size: int, bold: bool = False):
    """A font for captions; if none is found, frames are left without captions."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for f in (FONT_BOLD if bold else []) + FONT_PATHS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return None


def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def caption_frame(img: np.ndarray, title: str, phase: str, stats: str, fonts) -> np.ndarray:
    if fonts[0] is None:
        return img
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = im.size
    d.rectangle([0, 0, w, 92], fill=(10, 14, 22, 170))
    d.text((28, 16), title, font=fonts[1], fill=(255, 255, 255, 255))
    d.text((28, 54), phase, font=fonts[0], fill=(255, 214, 120, 255))
    d.rectangle([0, h - 52, w, h], fill=(10, 14, 22, 150))
    d.text((28, h - 40), stats, font=fonts[2], fill=(225, 232, 240, 255))
    return np.array(Image.alpha_composite(im, layer).convert("RGB"))


def phase_text(t: float, a) -> str:
    if t < 1.0:
        return "Start: drones on the ground"
    if t < 4.0:
        return "Climbing to flight altitude"
    if t < 6.0:
        return "Each drone flies its own way: not a flock yet"
    if a.falcon and a.falcon_time <= t < a.falcon_time + 8.0:
        return "Falcon attack: the flock evades it, like a flock of pigeons"
    if a.falcon and t >= a.falcon_time + 8.0:
        return "The falcon is gone: the flock regroups"
    if getattr(a, "wind", 0) > 0 or getattr(a, "gust", 0) > 0:
        return "Gusty wind: the flock holds formation, each drone leans into the wind (blue arrow)"
    return "Bird rules: each drone watches its 7 nearest neighbors, and the flock forms on its own"


def draw_wind_arrow(scn, look, wvec, ws):
    """Wind arrow above the flock: length proportional to speed."""
    if ws < 0.3 or scn.ngeom >= scn.maxgeom:
        return
    d = np.array([wvec[0], wvec[1], 0.0]) / ws
    start = np.asarray(look) + np.array([0, 0, 3.0]) - d * 0.35 * ws
    end = start + d * 0.7 * ws
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array([0.3, 0.75, 1.0, 0.9], np.float32))
    mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.12, start, end)
    scn.ngeom += 1


def make_video(sim: FlockSim, path: str):
    try:
        import imageio.v2 as imageio
    except ImportError:
        sys.exit("Video needs imageio: pip install imageio imageio-ffmpeg")
    a = sim.a
    r = mujoco.Renderer(sim.model, a.height, a.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    trails = [deque(maxlen=int(a.trail * a.fps)) for _ in range(a.n)]
    cols = np.array([[0.95, 0.35, 0.25], [0.25, 0.6, 0.95], [0.3, 0.85, 0.4], [0.95, 0.8, 0.2],
                     [0.75, 0.4, 0.9], [0.2, 0.85, 0.85], [0.95, 0.55, 0.75], [0.6, 0.6, 0.6]])
    writer = imageio.get_writer(path, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    state = {"look": None}
    fonts = (load_font(24), load_font(30, bold=True), load_font(22))
    title = a.title or f"Flock of {a.n} {'X500' if a.drone == 'x500' else 'X690' if a.drone == 'x690' else ''} drones flying by bird rules · MuJoCo simulation"

    def frame(t):
        p = sim.data.xpos[sim.bid]
        c = p.mean(0)
        state["look"] = c if state["look"] is None else 0.9 * state["look"] + 0.1 * c
        spread = float(np.max(np.linalg.norm(p - c, axis=1)))
        cam.lookat[:] = state["look"]
        cam.distance = float(np.clip(6 + 2.2 * spread, 7, 40))
        cam.azimuth = -60 + 8 * t
        cam.elevation = -22
        r.update_scene(sim.data, cam, opt)
        scn = r.scene
        for i in range(a.n):
            trails[i].append(p[i].copy())
            pts = list(trails[i])
            for j, q in enumerate(pts[:-1]):
                if scn.ngeom >= scn.maxgeom:
                    break
                alpha = 0.15 + 0.6 * j / max(len(pts), 1)
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.04, 0, 0]), q, np.eye(3).ravel(),
                                    np.r_[cols[i % len(cols)], alpha].astype(np.float32))
                scn.ngeom += 1
        v = np.stack([sim.data.qvel[k:k + 3] for k in sim.vadr])
        sp = np.linalg.norm(v[:, :2], axis=1)
        u = v[:, :2] / np.maximum(sp, 1e-6)[:, None]
        dd = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(a.n) * 1e9
        stats = (f"t = {t:4.1f} s    flock order: {fmt(float(np.linalg.norm(u.mean(0))))} of 1    "
                 f"nearest neighbor: {fmt(float(dd.min(1).mean()), 1)} m    speed: {fmt(float(sp.mean()), 1)} m/s")
        if sim.wind.on:                     # with wind the line is shorter so everything fits
            ws = float(np.linalg.norm(sim.W[:, :2].mean(0)))
            tilt = np.degrees(np.arccos(np.clip(sim.data.xmat[sim.bid][:, 8], -1, 1)))
            stats = (f"t = {t:4.1f} s   order: {fmt(float(np.linalg.norm(u.mean(0))))}   "
                     f"neighbor: {fmt(float(dd.min(1).mean()), 1)} m   speed: {fmt(float(sp.mean()), 1)} m/s   "
                     f"wind: {fmt(ws, 1)} m/s   tilt: {fmt(float(tilt.mean()), 0)}°")
            draw_wind_arrow(scn, state["look"], sim.W.mean(0), ws)
        writer.append_data(caption_frame(r.render(), title, phase_text(t, a), stats, fonts))

    sim.run(on_frame=frame)
    writer.close()
    r.close()


def make_photo(args, path: str):
    """Close-up of one drone with part labels (simplified 3D model, not a photo)."""
    from PIL import Image, ImageDraw
    import copy
    a = copy.copy(args)
    a.n, a.falcon, a.width, a.height = 1, False, 1600, 1000
    sim = FlockSim(a)
    m, d = sim.model, sim.data
    q = sim.qadr[0]
    d.qpos[q:q + 7] = [0, 0, 1.0, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, a.height, a.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, 0.93]
    cam.distance, cam.azimuth, cam.elevation = 1.2, 140, -20
    r.update_scene(d, cam)
    img = Image.fromarray(r.render()).convert("RGBA")
    c0, c1 = r.scene.camera[0], r.scene.camera[1]
    pos = (np.array(c0.pos) + np.array(c1.pos)) / 2          # midpoint between the stereo camera "eyes"
    fwd, up = np.array(c0.forward), np.array(c0.up)
    right = np.cross(fwd, up)
    fy = 1.0 / np.tan(np.radians(m.vis.global_.fovy) / 2)

    def proj(pt):
        rel = np.asarray(pt) - pos
        z = rel @ fwd
        return (a.width / 2 + (rel @ right) / z * (a.height / 2) * fy,
                a.height / 2 - (rel @ up) / z * (a.height / 2) * fy)

    if args.drone != "x500":
        img.convert("RGB").save(path)
        return
    A_ = _A
    parts = [   # label, note, point on the model, side
        ("GPS M10 on a mast", "arrow forward", (-.05, 0, 1.124), "left"),
        ("2216-class 920 KV motor", "with a 20 A ESC on the arm", (-A_, -A_, 1.02), "left"),
        ("LiPo 4S battery", "3000-5000 mAh", (.07, -.024, .95), "left"),
        ("Ski landing gear, 215 mm tall", "curved tips do not catch the ground", (-.16, -.1, .815), "left"),
        ("Inflatable 70 mm wheels", "soften the touchdown and let it roll", (.07, -.138, .805), "right"),
        ("Pixhawk-standard controller", "PX4 flight stack", (.02, .015, 1.028), "right"),
        ("Carbon fiber frame", "144x144 mm plates, 16 mm tube arms", (A_ * .55, A_ * .55, 1.0), "right"),
        ("10-inch props (1045)", "4 pcs, 500 mm wheelbase", (A_ + .1, -A_, 1.03), "right"),
    ]
    big, small, ttl = load_font(28, bold=True), load_font(22), load_font(32, bold=True)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    pts = [(nm, sub, proj(p3), sd) for nm, sub, p3, sd in parts]
    for side in ("left", "right"):
        group = sorted([(nm, sub, xy) for nm, sub, xy, sd in pts if sd == side], key=lambda x: x[2][1])
        y_next = 150
        for nm, sub, (px, py) in group:
            ty = max(py - 30, y_next)
            y_next = ty + 86
            tw = max(dr.textlength(nm, font=big), dr.textlength(sub, font=small))
            tx = 40 if side == "left" else a.width - 40 - tw
            ax = tx + tw + 12 if side == "left" else tx - 12
            dr.line([(ax, ty + 20), (px, py)], fill=(255, 255, 255, 230), width=3)
            dr.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 196, 64, 255), outline=(20, 20, 20, 255), width=2)
            dr.rounded_rectangle([tx - 12, ty - 8, tx + tw + 12, ty + 66], radius=10, fill=(12, 16, 24, 190))
            dr.text((tx, ty), nm, font=big, fill=(255, 255, 255, 255))
            dr.text((tx, ty + 36), sub, font=small, fill=(205, 214, 226, 255))
    dr.rectangle([0, 0, a.width, 110], fill=(12, 16, 24, 200))
    dr.text((40, 18), "Carbon fiber X500: roughly how your drone will look", font=ttl,
            fill=(255, 255, 255, 255))
    dr.text((40, 66), "Simplified 3D model from the simulation: shapes are approximate, sizes of an X500-class kit, "
                      "mass about 2 kg (estimate)", font=small, fill=(205, 214, 226, 255))
    Image.alpha_composite(img, layer).convert("RGB").save(path)


def view(sim: FlockSim):
    import time
    import mujoco.viewer
    with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
        t0 = time.time()

        def sync(t):
            v.sync()
            lag = t - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
            return v.is_running()
        sim.run(realtime_sync=sync)


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_main(args)


def build_parser():
    p = argparse.ArgumentParser(description="A quadcopter flock in MuJoCo that follows bird rules.")
    p.add_argument("--n", type=int, default=8, help="number of drones (8)")
    p.add_argument("--drone", choices=list(DRONES), default="x500",
                   help="drone model: x500 (default), x690 (long-endurance drone) or x2")
    p.add_argument("--mass", type=float, help="drone mass with battery, kg (X500: estimate 2.0)")
    p.add_argument("--thrust-max", type=float, help="maximum thrust of one motor, N (X500: estimate 11)")
    p.add_argument("--photo", help="save a close-up of one drone to a .png and exit")
    p.add_argument("--gear", choices=["skis_wheels", "skis", "skids"], default="skis_wheels",
                   help="X500 landing gear: skis with wheels (default), skis, straight skids")
    p.add_argument("--duration", type=float, default=40.0, help="duration, s (40)")
    p.add_argument("--video", help="record a video to this .mp4")
    p.add_argument("--view", action="store_true", help="open a live MuJoCo window")
    p.add_argument("--falcon", action="store_true", help="a \"falcon\" flies through the flock")
    p.add_argument("--falcon-time", type=float, default=22.0, help="when the falcon appears, s (22)")
    p.add_argument("--policy", help="your model: file.py:ClassName (otherwise the bird rules)")
    p.add_argument("--units", choices=["si", "normalized"], default="si",
                   help="policy units: si (m, m/s) or normalized (like pigeon_pairs --normalize)")
    p.add_argument("--k", type=int, default=K_DEFAULT, help="how many nearest neighbors a drone sees (7)")
    p.add_argument("--spacing", type=float, default=None, help="desired distance between drones, m (2.5; X690: 3.2)")
    p.add_argument("--cruise", type=float, default=3.0, help="cruise speed, m/s (3)")
    p.add_argument("--alt", type=float, default=4.0, help="flight altitude, m (4)")
    p.add_argument("--vmax", type=float, default=5.0, help="speed limit, m/s (5)")
    p.add_argument("--amax", type=float, default=4.0, help="horizontal acceleration limit, m/s^2 (4)")
    p.add_argument("--d-min", type=float, help="the safety layer keeps drones at least this far apart, m (X500: 1.3; X2: 1)")
    p.add_argument("--title", help="video title")
    p.add_argument("--fence", type=float, default=30.0, help="fence radius, m (30)")
    p.add_argument("--max-range", type=float, default=30.0, help="neighbors beyond this many meters are not seen (30)")
    p.add_argument("--policy-dt", type=float, default=0.2, help="how often the policy thinks, s (0.2, like pigeons)")
    p.add_argument("--log", help="save policy observations and actions to .npz (training data)")
    p.add_argument("--metrics", default="metrics.json", help="where to write flock metrics")
    p.add_argument("--assets", default=str(Path(__file__).with_name("skydio_x2_assets")),
                   help="folder with the X2 mesh and texture (downloaded automatically)")
    p.add_argument("--no-mesh", action="store_true", help="draw drones with simple shapes")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--trail", type=float, default=2.5, help="trail length on the video, s")
    p.add_argument("--seed", type=int, default=0)
    w = p.add_argument_group("wind")
    w.add_argument("--wind", type=float, default=0.0, help="mean wind, m/s (0)")
    w.add_argument("--wind-dir", type=float, help="where the wind blows to, degrees from the X axis counterclockwise (random if omitted)")
    w.add_argument("--gust", type=float, default=0.0, help="gust strength, m/s (0); a gust lasts 1.5-4 s")
    w.add_argument("--turb", type=float, default=0.0, help="turbulence, standard deviation of speed, m/s (0)")
    w.add_argument("--body", choices=list(BODY_CDA), default="faired",
                   help="fairings: faired is the second drone with a body and arm fairings, bare is a bare frame")
    w.add_argument("--rotor-drag", type=float, default=None,
                   help="rotor drag, 1/s per unit mass at hover thrust (estimate: X500 0.25; X690 0.30)")
    w.add_argument("--no-wind-comp", dest="wind_comp", action="store_false",
                   help="turn off wind compensation in the controller (like PX4 without the velocity integrator)")
    w.add_argument("--yaw", choices=["motion", "air"], default="motion",
                   help="where the nose points: motion follows the motion, air faces the oncoming air like a bird")
    w.add_argument("--tilt-max", type=float, default=35.0, help="tilt limit, degrees (35; PX4 default is 45)")
    return p


def run_main(args):
    spec = DRONES[args.drone]
    if args.d_min is None:                     # X500 has 10" props: span ~0.76 m; X690 has 18" props: ~1.15 m
        args.d_min = spec.get("d_min", 1.3 if args.drone == "x500" else 1.0)
    if args.spacing is None:
        args.spacing = spec.get("spacing", 2.5)
    if args.photo:
        make_photo(args, args.photo)
        print(f"Image: {args.photo}")
        return

    sim = FlockSim(args)
    print(f"Drone: {sim.spec['title']}. Drones: {args.n}, mass {sim.mass:.2f} kg, thrust up to {4 * sim.f_max:.0f} N, "
          f"policy: {args.policy or 'bird rules'}")
    if args.view:
        view(sim)
    elif args.video:
        make_video(sim, args.video)
        print(f"Video: {args.video}")
    else:
        sim.run()

    mt = sim.metrics
    late = [x for x in mt if x["t"] >= 15.0] or mt
    summary = {
        "drones": args.n, "duration_s": args.duration, "policy": args.policy or "bird_rules",
        "crashed": int(sim.crashed.sum()),
        "polarization_start": mt[0]["polarization"] if mt else None,
        "polarization_after_15s_mean": round(float(np.mean([x["polarization"] for x in late])), 3) if late else None,
        "min_distance_m": round(float(min(x["min_dist"] for x in mt)), 3) if mt else None,
        "nn_distance_mean_m": round(float(np.mean([x["nn_dist"] for x in late])), 3) if late else None,
        "speed_mean_m_s": round(float(np.mean([x["speed"] for x in late])), 3) if late else None,
        "wind": {"mean_m_s": args.wind, "dir_deg": round(sim.wind_dir, 1), "gust_m_s": args.gust, "turb_m_s": args.turb,
                 "body": args.body, "rotor_drag": args.rotor_drag, "compensation": args.wind_comp, "yaw": args.yaw},
        "tilt_mean_deg": round(float(np.mean([x["tilt_mean"] for x in late])), 1) if late else None,
        "tilt_max_deg": round(float(max(x["tilt_max"] for x in late)), 1) if late else None,
        "motor_saturation_pct": round(100 * float(np.mean(sim.sat_log)), 2) if sim.sat_log else None,
        **power_summary(sim),
        "timeline": mt,
    }
    Path(args.metrics).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.log and sim.log_obs:
        np.savez_compressed(args.log, obs=np.stack(sim.log_obs), act=np.stack(sim.log_act),
                            t=np.array(sim.log_t), obs_names=np.array(sim.names),
                            wind=np.array([x["wind"] for x in sim.metrics], np.float32),
                            act_names=np.array(["act_acc_fwd", "act_acc_left"]))
        print(f"Log of observations and actions: {args.log}")
    print(f"Crashed: {summary['crashed']} of {args.n}")
    print(f"Flock order (1 = all fly the same way): at the start {summary['polarization_start']}, "
          f"after 15 s on average {summary['polarization_after_15s_mean']}")
    print(f"Closest approach: {summary['min_distance_m']} m; nearest neighbor on average "
          f"{summary['nn_distance_mean_m']} m; speed {summary['speed_mean_m_s']} m/s")
    if sim.wind.on:
        print(f"Wind {args.wind:g} m/s (blowing to {sim.wind_dir:.0f} deg), gusts {args.gust:g}, turbulence {args.turb:g}: "
              f"mean tilt {summary['tilt_mean_deg']} deg, max {summary['tilt_max_deg']} deg, "
              f"motors saturated {summary['motor_saturation_pct']}% of the time")


if __name__ == "__main__":
    main()
