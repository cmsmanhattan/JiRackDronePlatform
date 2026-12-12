# JiRack Drone X690

**A quadcopter that stays up for about 43 minutes, flies through rain, and moves in a flock the way pigeons do.**

Designed by Konstantin Grabko. Design and simulation stage, 2026.

[Watch the flock](#flies-like-a-flock-of-pigeons) · [Read the article (PDF)](article/one_smooth_skin_article_en.pdf) · [Run the simulation](#run-the-simulation)

![Rendering of the X690: a white streamlined quadcopter with a rounded body, four slim arms ending in motor pods, a GPS dome on a mast and skis with wheels](images/hero.png)

## Five times longer in the air

The earlier design, an X500-class frame on 10-inch props and a LiPo pack, came out at 8 to 9 minutes of hover.
The X690 gets its time from a wider frame, 18-inch props and a Li-ion pack.

![Hover time: X500 8 to 9 minutes, X690 about 43 minutes](images/flight_time.png)

| | Hover time |
| --- | --- |
| X500 (earlier design) | 8–9 min |
| **X690** | **about 43 min** |

Both figures are estimates from motor and prop bench data. With drag losses and wind the X690 comes to about
39 minutes. The first flight log will give the real number.

## One smooth skin

Most hobby drones are a bare frame with parts bolted on. The X690 is wrapped in a single streamlined surface:
the body is a flattened ellipsoid, and the arms, motor pods, legs and battery pod grow out of it without corners.
The surface is then cut into panels that fit a home 3D printer.

The skin is shaped so that water runs off rather than in. Vents have small labyrinths behind them, seams overlap
like roof tiles, and the low points have drain holes. It is not waterproof, but it is meant to keep flying in rain.
The GPS sits under a dome made of plain plastic, so the satellite signal passes through.

![Front view of the X690: arms grow out of the rounded body into motor pods, two faired legs come down to skis with wheels](images/front_view.png)

*Front view. The props are drawn as translucent discs.*

![Labeled rendering of the skin: GPS dome, canopy, arm fairings, motor pod, battery pod, leg fairing, faired brace, skid tips and wheel pods](images/assembly_fairings.png)

*The skin and what each part does. The inset shows the battery pod from below; it comes off downward.*

![Labeled rendering of the frame with the skin removed](images/assembly.png)

*Under the skin: printed center plates, carbon fiber arms, a battery tray and telescopic landing struts with oil shock absorbers.*

## Built for long flights

Hover power drops as prop area grows. For the same thrust, an 18-inch prop pushes about three times more air than
a 10-inch one, but more slowly, and that costs less energy. On this drone the 10-inch props gave about 7 grams of
thrust per watt; the 18-inch props give about 11.

Li-ion cells store about 250 Wh per kilogram against about 170 for LiPo, and they deliver enough current for slow,
large props. The battery is a third of the drone's mass, on purpose.

Several motor, prop, frame and battery combinations were compared. The 18-inch setup was chosen because it keeps
enough spare thrust for wind and rain even at the end of the pack.

| | |
| --- | --- |
| Frame | 690 mm motor to motor |
| Motors and props | 5006-class 300 KV outrunners, 18 × 6.1 inch carbon props |
| Battery | Li-ion 6S3P, eighteen 21700 cells, 324 Wh |
| Mass | about 3.9 kg ready to fly |
| Thrust to weight | 2.7 at mid-discharge, 2.1 at the end |
| Hover power | about 380 W |
| Onboard computer | NVIDIA Jetson, plus a Pixhawk-standard flight controller running PX4 |
| Sourcing | Parts are specified by class, not brand, so the drone can be built from NDAA-compliant components |

![Cutaway of an arm: the motor sits on a printed mount at the end of a carbon tube, and the speed controller lies inside the arm fairing](images/motor_closeup.png)

*The speed controller rides inside the arm fairing, in the prop's airflow.*

## Flies like a flock of pigeons

Each drone looks only at its seven nearest neighbors and, five times a second, decides how to speed up and turn.
Nobody leads, yet the group lines up, keeps its spacing and turns together. These are the same rules a pigeon flock
follows.

A safety layer sits under the rules. It holds altitude, keeps drones apart and inside a fence, and caps speed, so a
bad decision never becomes a collision. Below that, a flight controller turns the wanted motion into thrust for the
four motors, the way PX4 does on the real drone.

Click a picture to open the video.

[![Eight X690s in 8 m/s wind with 4 m/s gusts](images/poster_x690_wind.jpg)](video/x690_flock_wind.mp4)

*Eight X690s in 8 m/s wind with 4 m/s gusts. Each one leans into the wind (blue arrow) and the flock holds together.*

| [![A falcon dives at the flock](images/poster_falcon.jpg)](video/x500_flock_falcon_demo.mp4) | [![The earlier X500 in the same wind](images/poster_x500_wind.jpg)](video/x500_flock_wind.mp4) |
| --- | --- |
| A "falcon" dives at the flock. The drones scatter and regroup, as pigeons do. | The earlier X500 in the same wind, for comparison. |

The rules can be replaced with a learned model. The repository includes a script that turns GPS tracks of real
pigeon flocks into "what the bird sees, what it does" training pairs, in the same format the simulation uses.
A model trained on pigeons plugs straight into the simulator.

**Flock of 8 drones in 8 m/s wind with 4 m/s gusts, 32 seconds (MuJoCo)**

| | X500 | X690 |
| --- | --- | --- |
| Crashed | 0 of 8 | 0 of 8 |
| Flock order after 15 s (1 = all fly the same way) | 0.998 | 0.992 |
| Nearest neighbor on average | 2.20 m | 2.95 m |
| Closest approach | 1.65 m | 2.15 m |
| Tilt, mean and max | 15.9° / 30.7° | 17.9° / 33.7° |
| Power and time on the battery | not modeled | **372 W, 44 min** |

## Wind and landing

A single drone tries to hold a point at 4 m while the wind blows from the side with gusts and turbulence.
The controller estimates the wind and leans against it, like the velocity integrator in PX4. The limit comes from
how far the drone is allowed to tilt.

**Strongest side wind in which the drone still holds its point**

| Tilt limit | X500 | X690 |
| --- | --- | --- |
| 35°, as in the flock simulation | 14 m/s | **16 m/s** |
| 45°, the PX4 default | 18 m/s | **20 m/s** |

Turning the nose into the wind, as a bird does, cuts the drift: at 16 m/s the X690 wanders 0.8 m on average
instead of 1.2 m.

**Landing.** In a hard landing with the motors off, touching down at 2 m/s, neither drone flips. Moving along the
skis, the X690 simply rolls out on its wheels. Drifting sideways at 2 m/s it tilts up to 39°, because the legs stand
close together to leave room for the battery. The fix is procedural: land without sideways drift, which PX4's Land
and Position modes already do.

## The onboard brain

The drone plans with JiRack Federal, a language model from CMSManhattan built for robot task planning, robot action
calls and tool calling. It has about 9 billion parameters, was made for US federal research programs such as SBIR,
and has dedicated robot task and action tokens. It runs locally through llama.cpp on the Jetson, so the drone needs
no internet link to think.

The model plans; it never flies. It turns a plain-language order, such as "form a line and sweep the field", into
calls to a short list of drone tools, and every call passes a safety check before anything moves.

**Who does what, from slowest to fastest**

| Layer | Runs on | How often | Job |
| --- | --- | --- | --- |
| JiRack Federal | Jetson | every few seconds | Understands orders and picks tools: take off, set formation, go to, land, return home |
| Safety check | Jetson | every tool call | Rejects calls outside the geofence, battery or altitude limits |
| Flock rules | Jetson | 10–50 Hz | Keeps spacing and heading with neighbors |
| PX4 | Flight controller | 50 Hz – 1 kHz | Holds attitude and position, compensates wind, runs failsafes |

Like any language model, it can make mistakes, especially in actions that move machines. That is exactly why the
safety check sits between the model and the flight controller. Its evaluation results and its speed on the Jetson
are still to be published.

## Run the simulation

The flock simulation, the wind test and the landing test are in this repository. They need Python 3.10 or newer.

```bash
pip install mujoco numpy imageio imageio-ffmpeg
python simulation/drone_flock_sim.py --drone x690 --wind 8 --gust 4 --turb 1.2 --yaw air --video x690.mp4
python simulation/wind_test.py --drone x690
python simulation/landing_test.py --drone x690
```

On a Linux server without a display, put `MUJOCO_GL=egl` before the command. To plug in your own model, pass
`--policy my_model.py:MyPolicy`; the observation and action format is described at the top of `drone_flock_sim.py`.
All options: `python simulation/drone_flock_sim.py --help`.

## In this repository

| Path | What it is |
| --- | --- |
| [`index.html`](index.html) | this description as a web page for GitHub Pages (uses `images/`, `video/` and `fonts/`) |
| [`article/one_smooth_skin_article_en.pdf`](article/one_smooth_skin_article_en.pdf) | the full article: skin, endurance, flock and onboard brain, 6 pages |
| [`simulation/drone_flock_sim.py`](simulation/drone_flock_sim.py) | MuJoCo flock simulation with wind, gusts, turbulence and a "falcon" |
| [`simulation/wind_test.py`](simulation/wind_test.py), [`simulation/landing_test.py`](simulation/landing_test.py) | single-drone wind hold and hard-landing tests |
| [`simulation/results_x690.txt`](simulation/results_x690.txt) | summary of all simulation results, with the raw tables next to it |
| [`pigeon_pairs/`](pigeon_pairs/) | builds training pairs from real pigeon flock GPS tracks (data downloaded from Zenodo) |
| [`images/`](images/), [`video/`](video/) | renderings and simulation videos |

## Where the project stands

The drone exists as a checked 3D model and in simulation: every part closes into a printable solid, no two parts
collide at rest or with the landing gear compressed, and the skin has no sharp joints. Strength, vibration, fit on
real tubes and real wind loads are not tested yet. Test prints and first flights come next.

The figures here come from models with estimated coefficients, not from flight tests.

## Third-party material

- The simulation downloads the Skydio X2 model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, © Skydio / Google DeepMind).
- The pigeon flight data are not included: `pigeon_pairs.py` downloads them from
  [Zenodo record 6027115](https://zenodo.org/records/6027115) (Papadopoulou et al., 2022). Please cite the original authors.
- The page font is Archivo, under the SIL Open Font License 1.1 (`fonts/OFL.txt`).

## Copyright

Copyright © 2026 Konstantin Grabko. All rights reserved.

Printable parts, CAD sources and build documentation are not published.
