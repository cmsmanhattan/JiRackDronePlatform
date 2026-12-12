# X690: a long-endurance flocking quadcopter

A 690 mm quadcopter built to fly in a flock and in the rain: one smooth streamlined skin,
T-Motor MN5006 motors with 18-inch props, a Li-ion 6S3P pack and an onboard Jetson.
Estimated hover time is about 43 minutes, with a thrust-to-weight ratio of 2.7.

| Folder | What's inside |
| --- | --- |
| `article/` | the article "One Smooth Skin" (PDF, 6 pages) |
| `images/` | renders of the drone |
| `video/` | flock simulations: X690 in 8 m/s wind with gusts, X500 in the same wind, X500 flock evading a "falcon" |
| `simulation/` | the MuJoCo flock simulation, a wind test, a landing test, and their results (`results_x690.txt` is the summary) |
| `pigeon_pairs/` | turns GPS tracks of real pigeon flocks into "what the bird sees → what it does" training pairs |

## Run the simulation

```bash
pip install mujoco numpy imageio imageio-ffmpeg
python simulation/drone_flock_sim.py --drone x690 --wind 8 --gust 4 --turb 1.2 --yaw air --video x690.mp4
python simulation/wind_test.py --drone x690
python simulation/landing_test.py --drone x690
```

On a Linux server without a display, put `MUJOCO_GL=egl` before the command.
All options: `python simulation/drone_flock_sim.py --help`.

## Third-party material

- The simulation downloads the Skydio X2 model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, © Skydio / Google DeepMind).
- The pigeon flight data are not included: `pigeon_pairs.py` downloads them from
  [Zenodo record 6027115](https://zenodo.org/records/6027115). Please cite the original authors.

## Copyright

Copyright © 2026 Konstantin Grabko. All rights reserved.

The printable parts, CAD sources and build documentation are not published.
