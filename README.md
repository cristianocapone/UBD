# HSAC — Heterogeneous SAC with Gating (Unitree Go1)

SAC experiments on a Unitree Go1 quadruped in MuJoCo.  
The agent is trained to walk in a **random direction** (drawn each episode from {−90°, −45°, 0°, +45°, +90°}) encoded as a 2D unit vector appended to the observation.

## Models

| Script | Architecture |
|---|---|
| `run_mlp.py` | MLP baseline (2 hidden layers, 256 units) |
| `run_mlp_large.py` | MLP Large — same actor, 3-layer critic (parameter-matched to GXY) |
| `run_gxy.py` | GXY — mixture-of-experts gating, independent G in actor and critic |
| `run_gshares.py` | GShares — actor and critic share the same G layer |

## Running experiments

```bash
cd SAC_RANDOM_DIR_5reps
mkdir -p models plots
python run_mlp.py
python run_mlp_large.py
python run_gxy.py
python run_gshares.py
```

Each script runs 5 repetitions × 20 000 episodes (500 frames each).  
Checkpoints and reward arrays are saved under `SAC_RANDOM_DIR_5reps/models/` and `SAC_RANDOM_DIR_5reps/`.

## Analysis / figures

```bash
# Paper figure (PC distributions + reward curves)
python plot_paper_figure.py

# GXY G-activation analysis
python plot_gxy_analysis.py

# PC distribution comparison across all three architectures
python plot_pc_distributions.py
```

Analysis scripts load models from `models/` (original experiment checkpoints) and reward curves from `results_orig/`.

## Dependencies

```
mujoco
torch
numpy
scipy
matplotlib
tqdm
```
