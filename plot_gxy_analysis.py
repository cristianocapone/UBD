"""Generate three figures for the _orig experiment GXY analysis."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import mujoco
from scipy.spatial.transform import Rotation as Rot

# ── Architecture (exact match to original notebooks) ───────────────────────
class Actor(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, hidden_dim=256, k=4):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.g_layer = nn.Linear(obs_dim, k)
        self.y_layers = nn.ModuleList([nn.Linear(hidden_dim, act_dim) for _ in range(k)])
        self.log_std_layer = nn.Linear(obs_dim, act_dim)

    def forward(self, obs):
        x = F.relu(self.l1(obs)); x = F.relu(self.l2(x))
        g = self.g_layer(obs); P, G = [], []
        for i, Y in enumerate(self.y_layers):
            gk = g[:, i].unsqueeze(-1); P.append(gk * Y(x)); G.append(gk)
        ls = torch.clamp(self.log_std_layer(obs), -2, 2)
        return torch.stack(P).sum(0), torch.exp(ls), torch.stack(G)

    def act(self, obs_np):
        obs_t = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            m, s, g = self(obs_t)
            xt = torch.distributions.Normal(m, s).rsample()
            yt = torch.tanh(xt)
            action = (0.863 * yt).squeeze().numpy()
            ga = g.squeeze().numpy()    # shape (4,)
        return action, ga


class Critic(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, k=4):
        super().__init__()
        self.l1_ag = nn.Linear(act_dim + obs_dim - 2, 256)
        self.l2_ag = nn.Linear(256, 256)
        self.l3_ag = nn.Linear(256, 256)
        self.g_layer = nn.Linear(obs_dim, k)
        self.y_layers = nn.ModuleList([nn.Linear(256, 1) for _ in range(k)])

    def forward(self, obs, act):
        x = F.relu(self.l1_ag(torch.cat([act, obs[:, :-2]], dim=-1)))
        x = F.relu(self.l2_ag(x)); x = F.relu(self.l3_ag(x))
        g = self.g_layer(obs); P, G = [], []
        for i, Y in enumerate(self.y_layers):
            gk = g[:, i].unsqueeze(-1); P.append(gk * Y(x)); G.append(gk)
        return torch.stack(P).sum(0).squeeze(-1), g

    def g_val(self, obs_np, act_np):
        obs_t = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        act_t = torch.tensor(act_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _, g = self(obs_t, act_t)
        return g.squeeze().numpy()


# ── Load best GXY rep ───────────────────────────────────────────────────────
best_rep, best_r = 0, -np.inf
for rep in range(5):
    v = np.mean(np.load(f"results_orig/rewards_5reps_rep{rep}_ng4.npy")[-500:])
    if v > best_r:
        best_r = v; best_rep = rep
print(f"Using rep {best_rep}, final avg reward {best_r:.1f}")

ck     = torch.load(f"models/sac_dog_5reps_rep{best_rep}.pth", map_location="cpu", weights_only=False)
actor  = Actor();  actor.load_state_dict(ck['actor']);   actor.eval()
critic = Critic(); critic.load_state_dict(ck['critic1']); critic.eval()

# ── MuJoCo env ─────────────────────────────────────────────────────────────
mj = mujoco.MjModel.from_xml_path("unitree_go1_custom_2/scene.xml")
d  = mujoco.MjData(mj)

THETAS = [0.0, np.pi/4, -np.pi/4]
LABELS = ["0°", "+45°", "-45°"]
COLORS = ["tab:green", "tab:orange", "tab:blue"]
N_TRIALS = 15

# ── Collect rollouts ────────────────────────────────────────────────────────
all_Ga = {th: [] for th in THETAS}
all_Gc = {th: [] for th in THETAS}
lens   = {th: [] for th in THETAS}

for theta in THETAS:
    cd = np.array([np.cos(theta), np.sin(theta)])
    for trial in range(N_TRIALS):
        mujoco.mj_resetData(mj, d)
        obs = np.concatenate((d.qpos, d.qvel))
        Ga, Gc = [], []
        for _ in range(3000):
            obs_d  = np.concatenate([obs, cd])
            action, ga = actor.act(obs_d)
            gc = critic.g_val(obs_d, action)
            Ga.append(ga); Gc.append(gc)
            d.ctrl[:] = action; mujoco.mj_step(mj, d)
            euler = Rot.from_quat([d.qpos[4], d.qpos[5], d.qpos[6], d.qpos[3]]).as_euler('xyz', degrees=True)
            if abs(euler[1]) > 15 or abs(euler[0]) > 15 or abs(euler[2]) > 90 or d.qpos[2] < 0.2:
                break
            obs = np.concatenate((d.qpos, d.qvel))
        all_Ga[theta].append(np.array(Ga))
        all_Gc[theta].append(np.array(Gc))
        lens[theta].append(len(Ga))
        print(f"  {np.degrees(theta):.0f}° trial {trial}: {len(Ga)} steps")

long_Ga = {th: all_Ga[th][np.argmax(lens[th])] for th in THETAS}
long_Gc = {th: all_Gc[th][np.argmax(lens[th])] for th in THETAS}

# ── PCA ─────────────────────────────────────────────────────────────────────
def fit_pca(D):
    A = np.concatenate([np.concatenate(v) for v in D.values()])
    mu = A.mean(0)
    _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return mu, Vt

mu_a, Vt_a = fit_pca(all_Ga)
mu_c, Vt_c = fit_pca(all_Gc)

def proj(arr, mu, Vt):
    return (arr - mu) @ Vt.T[:, :2]


# ════════════════════════════════════════════════════════════════════════════
# FIG 1: Median comparison
# ════════════════════════════════════════════════════════════════════════════
ORIG = {
    "MLP":        ("mlp_rep",       "",      "tab:blue"),
    "MLP large":  ("mlp_large_rep", "",      "tab:cyan"),
    "GXY":        ("5reps_rep",     "_ng4",  "tab:orange"),
    "GShares":    ("sharedG_rep",   "_ng4",  "tab:green"),
}

def rolling_median(v, w=100):
    return np.array([np.median(v[max(0, i-w+1):i+1]) for i in range(len(v))])

fig1, ax1 = plt.subplots(figsize=(10, 5))
for name, (pref, suf, col) in ORIG.items():
    mats = []
    for rep in range(5):
        f = Path(f"results_orig/rewards_{pref}{rep}{suf}.npy")
        if f.exists():
            mats.append(rolling_median(np.load(f), 100))
    if not mats:
        continue
    ml  = min(len(m) for m in mats)
    mat = np.stack([m[:ml] for m in mats])
    ep  = np.arange(ml)
    ax1.plot(ep, np.median(mat, 0), color=col, label=name, lw=2)
    ax1.fill_between(ep, np.percentile(mat, 25, 0), np.percentile(mat, 75, 0),
                     color=col, alpha=0.2)
ax1.set_xlabel("Episode", fontsize=12)
ax1.set_ylabel("Median reward (rolling 100 ep)", fontsize=12)
ax1.set_title("Original experiment — median ± IQR (5 reps)", fontsize=13, fontweight='bold')
ax1.legend(fontsize=11); ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig("comparison_4models_orig_median.png", dpi=150)
fig1.savefig("comparison_4models_orig_median.pdf")
plt.close(fig1)
print("Fig1 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2: G trajectories in PC space
# ════════════════════════════════════════════════════════════════════════════
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.subplots_adjust(wspace=0.32, top=0.88, bottom=0.13, left=0.08, right=0.97)
fig2.suptitle("GXY — G trajectories in PC space  (○ start  ✕ end)", fontsize=12, fontweight='bold')

for ax, mu, Vt, Gd, title in zip(
        axes2,
        [mu_a, mu_c],
        [Vt_a, Vt_c],
        [long_Ga, long_Gc],
        ["Actor G — PC1 vs PC2 (longest trial per dir)",
         "Critic G — PC1 vs PC2 (longest trial per dir)"]):
    all_pts = []
    for theta, label, color in zip(THETAS, LABELS, COLORS):
        pc = proj(Gd[theta], mu, Vt)
        all_pts.append(pc)
        stride = max(1, len(pc) // 400)
        ax.plot(pc[::stride, 0], pc[::stride, 1], color=color, lw=1.4, alpha=0.85,
                label=f"{label} ({len(pc)} steps)")
        ax.plot(pc[0, 0],  pc[0, 1],  'o', color=color, ms=8, zorder=5)
        ax.plot(pc[-1, 0], pc[-1, 1], 'X', color=color, ms=8, zorder=5)
    all_pts = np.concatenate(all_pts)
    for i, (setter, vals) in enumerate([(ax.set_xlim, all_pts[:, 0]),
                                         (ax.set_ylim, all_pts[:, 1])]):
        lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
        pad = (hi - lo) * 0.15 or 0.5
        setter(lo - pad, hi + pad)
    ax.set_xlabel("PC1", fontsize=11); ax.set_ylabel("PC2", fontsize=11)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize='small', loc='upper right')
    ax.grid(True, alpha=0.3)

fig2.savefig("gxy_G_trajectory_PC.png", dpi=150)
fig2.savefig("gxy_G_trajectory_PC.pdf")
plt.close(fig2)
print("Fig2 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3: G distribution in PC1-PC2 space (scatter + KDE contours per direction)
# ════════════════════════════════════════════════════════════════════════════
from scipy.stats import gaussian_kde

fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig3.subplots_adjust(wspace=0.32, top=0.88, bottom=0.13, left=0.08, right=0.97)
fig3.suptitle("GXY — G distribution in PC space  (15 trials × all timesteps, KDE contours)",
              fontsize=12, fontweight='bold')

for ax, mu, Vt, Gall, title in zip(
        axes3,
        [mu_a, mu_c],
        [Vt_a, Vt_c],
        [all_Ga, all_Gc],
        ["Actor G — PC1 vs PC2", "Critic G — PC1 vs PC2"]):

    all_pts = []
    for theta, label, color in zip(THETAS, LABELS, COLORS):
        # stack all timesteps from all trials
        pts = np.concatenate([proj(t, mu, Vt) for t in Gall[theta]])  # (N, 2)
        all_pts.append(pts)

        # scatter (subsampled for readability)
        stride = max(1, len(pts) // 800)
        ax.scatter(pts[::stride, 0], pts[::stride, 1],
                   color=color, alpha=0.15, s=4, zorder=1)

        # KDE contours
        try:
            kde = gaussian_kde(pts.T, bw_method=0.15)
            xlo, xhi = pts[:, 0].min(), pts[:, 0].max()
            ylo, yhi = pts[:, 1].min(), pts[:, 1].max()
            xg = np.linspace(xlo, xhi, 80)
            yg = np.linspace(ylo, yhi, 80)
            XX, YY = np.meshgrid(xg, yg)
            ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
            # draw contours at 30%, 60%, 85% of peak density
            levels = [ZZ.max() * f for f in (0.10, 0.35, 0.65)]
            ax.contour(XX, YY, ZZ, levels=levels, colors=[color],
                       linewidths=[0.8, 1.2, 1.8], alpha=0.85, zorder=2)
        except Exception:
            pass

        # invisible proxy for legend
        ax.scatter([], [], color=color, s=30, label=label)

    # robust axis limits across all directions
    all_pts_cat = np.concatenate(all_pts)
    for i, (setter, vals) in enumerate([(ax.set_xlim, all_pts_cat[:, 0]),
                                         (ax.set_ylim, all_pts_cat[:, 1])]):
        lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
        pad = (hi - lo) * 0.15 or 0.5
        setter(lo - pad, hi + pad)

    ax.set_xlabel("PC1", fontsize=11); ax.set_ylabel("PC2", fontsize=11)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize='small', loc='upper right')
    ax.grid(True, alpha=0.25)

fig3.savefig("gxy_G_distribution.png", dpi=150)
fig3.savefig("gxy_G_distribution.pdf")
plt.close(fig3)
print("Fig3 saved.")
