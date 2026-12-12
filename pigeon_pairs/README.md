# pigeon_pairs: training pairs from pigeon flock flights

The script downloads GPS tracks of real pigeon flocks and turns them into
**"what the bird sees → how it changes its motion"** pairs that can be used to teach a model to fly a drone.

## Usage

```bash
pip install numpy pandas
python pigeon_pairs.py                 # downloads the data (~17 MB) and builds the pairs in out/
python pigeon_pairs.py --normalize     # the same in dimensionless units, for transfer to drones
python pigeon_pairs.py --jsonl         # also writes pairs.jsonl for an agent model
```

If the automatic download fails, download `all_emp_data.csv` from
https://zenodo.org/records/6027115 and pass the path: `python pigeon_pairs.py --input all_emp_data.csv`.

Useful options: `--k 7` (how many nearest neighbors a bird sees), `--horizon 1`
(how many 0.2 s steps ahead the action is taken), `--max-range 100` (neighbors beyond this many meters are not seen).

## What each row contains

Everything is in the bird's own frame: `fwd` means "forward along the course", `left` means "to the left".
The observation is built only from the past and present, never from the future.

| Part | Columns | Meaning |
| --- | --- | --- |
| Observation | `self_speed` | own speed |
| | `nbJ_fwd`, `nbJ_left`, `nbJ_dist` | where the J-th nearest neighbor is |
| | `nbJ_vfwd`, `nbJ_vleft` | how it moves relative to the bird |
| | `nbJ_valid` | 1 if the neighbor exists; 0 marks an empty slot |
| | `pred_present`, `pred_dist` | whether the robotic falcon is present and how far (300 m = far or absent) |
| Action | `act_dspeed` | change in speed |
| | `act_turn_deg`, `act_turn_rate_deg_s` | turn per step and turn rate (positive = left) |
| | `act_acc_fwd`, `act_acc_left` | forward and sideways acceleration |
| Bookkeeping | `flight`, `bird`, `time`, `condition`, `split` | flight, bird, time, with or without predator, train/val/test |

The train/val/test split is done **by whole flights**, so a model never peeks into the same flight.

## Feeding it to a model

```python
import numpy as np
d = np.load("out/pairs.npz")
X, Y, split = d["X"], d["Y"], d["split"]
X_train, Y_train = X[split == "train"], Y[split == "train"]
X_test,  Y_test  = X[split == "test"],  Y[split == "test"]
```

At the end the script prints the R² of a simple linear model on the test set. That is the bar: if your model
does not beat it, it has not learned anything beyond the obvious.

## Transfer to a drone

Pigeons fly at about 20 m/s, about 1–2 m apart, while a small indoor drone flies at about 1 m/s.
The `--normalize` flag divides lengths by the typical distance to a neighbor and speeds by the typical
flight speed. A rule like "stay one neighbor behind and to the left" then carries over to any scale.
On a drone the action maps naturally onto velocity commands:
`act_dspeed` → forward speed, `act_turn_rate_deg_s` → yaw rate.

## Good to know

- Motion here is planar: the script uses only latitude and longitude.
- The predator is known only by distance; its direction is not in the data.
- Bird turns are noisy and only weakly predictable from neighbors over 0.2 s. Do not expect high accuracy:
  compare your model with the linear baseline, not with perfection.
- The Hungarian group's data (Nagy et al., 2010) are password-protected and available from the authors on request.

## Source

Papadopoulou M., Hildenbrandt H., Sankey D.W.E., Portugal S.J., Hemelrijk C.K. (2022).
*Data from: Emergence of splits and collective turns in pigeon flocks under predation.*
Dryad, doi:10.5061/dryad.905qfttkc. License CC0. Please cite this work when you publish results.
