"""
PC1 vs PC2 distributions:
  MLP      → 1 panel:  action PC
  GShares  → 2 panels: action PC | G PC
  GXY      → 3 panels: action PC | G_actor PC | G_critic PC
Layout: 2 rows × 3 cols
  Row 0: MLP action | GShares action | GShares G
  Row 1: GXY action | GXY G_actor   | GXY G_critic
Points (subsampled, colored by direction) + Gaussian ellipses (1σ solid, 2σ dashed).
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import mujoco
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path

# ── Architectures ─────────────────────────────────────────────────────────────
class ActorMLP(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, h=256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, h); self.l2 = nn.Linear(h, h)
        self.mean_layer = nn.Linear(h, act_dim)
        self.log_std_layer = nn.Linear(h, act_dim)
    def forward(self, obs):
        x = F.relu(self.l1(obs)); x = F.relu(self.l2(x))
        return self.mean_layer(x)
    def get_action(self, obs_t):
        with torch.no_grad(): return self(obs_t).squeeze().numpy()

class ActorGXY(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, h=256, k=4):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, h); self.l2 = nn.Linear(h, h)
        self.g_layer = nn.Linear(obs_dim, k)
        self.y_layers = nn.ModuleList([nn.Linear(h, act_dim) for _ in range(k)])
        self.log_std_layer = nn.Linear(obs_dim, act_dim)
    def forward(self, obs):
        x = F.relu(self.l1(obs)); x = F.relu(self.l2(x))
        g = self.g_layer(obs); P, G = [], []
        for i, Y in enumerate(self.y_layers):
            gk = g[:, i].unsqueeze(-1); P.append(gk * Y(x)); G.append(gk)
        ls = torch.clamp(self.log_std_layer(obs), -2, 2)
        return torch.stack(P).sum(0), torch.exp(ls), torch.stack(G)
    def get_action(self, obs_t):
        with torch.no_grad():
            m, s, _ = self(obs_t)
            xt = torch.distributions.Normal(m, s).rsample()
            return (0.863 * torch.tanh(xt)).squeeze().numpy()
    def get_g(self, obs_t):
        with torch.no_grad():
            _, _, g = self(obs_t)
            return g.squeeze().numpy()  # (4,)

class CriticGXY(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, k=4):
        super().__init__()
        self.l1_ag = nn.Linear(act_dim + obs_dim - 2, 256)
        self.l2_ag = nn.Linear(256, 256); self.l3_ag = nn.Linear(256, 256)
        self.g_layer = nn.Linear(obs_dim, k)
        self.y_layers = nn.ModuleList([nn.Linear(256, 1) for _ in range(k)])
    def forward(self, obs, act):
        x = F.relu(self.l1_ag(torch.cat([act, obs[:, :-2]], -1)))
        x = F.relu(self.l2_ag(x)); x = F.relu(self.l3_ag(x))
        g = self.g_layer(obs); P, G = [], []
        for i, Y in enumerate(self.y_layers):
            gk = g[:, i].unsqueeze(-1); P.append(gk * Y(x)); G.append(gk)
        return torch.stack(P).sum(0).squeeze(-1), g
    def get_g(self, obs_t, act_t):
        with torch.no_grad():
            _, g = self(obs_t, act_t)
            return g.squeeze().numpy()  # (4,)

ActorGShares = ActorGXY

# ── Utilities ─────────────────────────────────────────────────────────────────
def best_rep(prefix, suffix, n=5):
    best, br = 0, -np.inf
    for r in range(n):
        f = Path(f"results_orig/rewards_{prefix}{r}{suffix}.npy")
        if not f.exists(): continue
        v = np.mean(np.load(f)[-500:])
        if v > br: br = v; best = r
    return best

def fit_pca(arrays):
    """arrays: list of (T, D) arrays from all directions."""
    A = np.concatenate(arrays)
    mu = A.mean(0); _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return mu, Vt

def proj2d(arr, mu, Vt):
    return (arr - mu) @ Vt.T[:, :2]

def draw_panel(ax, data_per_dir, labels, colors, title, max_scatter=300):
    """data_per_dir: list of (N,2) arrays, one per direction."""
    all_pts = np.concatenate(data_per_dir)
    mu_all, Vt_all = fit_pca(data_per_dir)   # shared PCA across directions
    for pts_raw, label, color in zip(data_per_dir, labels, colors):
        pts = proj2d(pts_raw, mu_all, Vt_all)
        # scatter (subsampled)
        idx = np.random.choice(len(pts), min(max_scatter, len(pts)), replace=False)
        ax.scatter(pts[idx, 0], pts[idx, 1], color=color, alpha=0.25, s=6, zorder=1)
        # Gaussian ellipse
        mu2  = pts.mean(0)
        cov  = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]; vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        for ns, (ls, lw, alpha) in zip([1, 2], [('-', 2.2, 0.9), ('--', 1.1, 0.5)]):
            w, h = 2 * ns * np.sqrt(np.abs(vals))
            ax.add_patch(Ellipse(mu2, w, h, angle=angle,
                                 edgecolor=color, facecolor='none',
                                 lw=lw, alpha=alpha, ls=ls, zorder=3))
        ax.scatter(*mu2, color=color, s=60, zorder=4)
        ax.scatter([], [], color=color, s=30, label=label)
    # axis limits
    pts_all = proj2d(np.concatenate(data_per_dir), mu_all, Vt_all)
    for i, setter in enumerate([ax.set_xlim, ax.set_ylim]):
        lo, hi = np.percentile(pts_all[:, i], 0.5), np.percentile(pts_all[:, i], 99.5)
        pad = (hi - lo) * 0.3 or 0.5; setter(lo - pad, hi + pad)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize='x-small', loc='best')
    ax.grid(True, alpha=0.2)

# ── MuJoCo ────────────────────────────────────────────────────────────────────
mj = mujoco.MjModel.from_xml_path("unitree_go1_custom_2/scene.xml")
d  = mujoco.MjData(mj)

THETAS = [0.0, np.pi/4, -np.pi/4]
LABELS = ["0°", "+45°", "-45°"]
COLORS = ["tab:green", "tab:orange", "tab:blue"]
N = 15

def rollout(actor, critic=None):
    """Returns dict {theta: {'action': [...], 'g_actor': [...], 'g_critic': [...]}}"""
    out = {th: {'action': [], 'g_actor': [], 'g_critic': []} for th in THETAS}
    for theta in THETAS:
        cd = np.array([np.cos(theta), np.sin(theta)])
        for trial in range(N):
            mujoco.mj_resetData(mj, d)
            obs = np.concatenate((d.qpos, d.qvel))
            a_list, ga_list, gc_list = [], [], []
            for _ in range(3000):
                obs_d = np.concatenate([obs, cd])
                obs_t = torch.tensor(obs_d, dtype=torch.float32).unsqueeze(0)
                action = actor.get_action(obs_t)
                act_t  = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
                a_list.append(action)
                if hasattr(actor, 'get_g'):
                    ga_list.append(actor.get_g(obs_t))
                if critic is not None:
                    gc_list.append(critic.get_g(obs_t, act_t))
                d.ctrl[:] = action; mujoco.mj_step(mj, d)
                euler = Rot.from_quat([d.qpos[4],d.qpos[5],d.qpos[6],d.qpos[3]]).as_euler('xyz',degrees=True)
                if abs(euler[1])>15 or abs(euler[0])>15 or abs(euler[2])>90 or d.qpos[2]<0.2: break
                obs = np.concatenate((d.qpos, d.qvel))
            out[theta]['action'].append(np.array(a_list))
            if ga_list: out[theta]['g_actor'].append(np.array(ga_list))
            if gc_list: out[theta]['g_critic'].append(np.array(gc_list))
            print(f"  {np.degrees(theta):.0f}° trial {trial}: {len(a_list)} steps")
    return out

# ── Load & collect ────────────────────────────────────────────────────────────
print("=== MLP ===")
r_mlp = best_rep("mlp_rep", "")
ck    = torch.load(f"models/sac_dog_mlp_rep{r_mlp}.pth", map_location="cpu", weights_only=False)
a_mlp = ActorMLP(); a_mlp.load_state_dict(ck['actor']); a_mlp.eval()
data_mlp = rollout(a_mlp)

print("\n=== GShares ===")
r_gs = best_rep("sharedG_rep", "_ng4")
ck   = torch.load(f"models/sac_dog_sharedG_rep{r_gs}.pth", map_location="cpu", weights_only=False)
a_gs = ActorGShares(); a_gs.load_state_dict(ck['actor']); a_gs.eval()
data_gs = rollout(a_gs)

print("\n=== GXY ===")
r_gxy = best_rep("5reps_rep", "_ng4")
ck    = torch.load(f"models/sac_dog_5reps_rep{r_gxy}.pth", map_location="cpu", weights_only=False)
a_gxy = ActorGXY();   a_gxy.load_state_dict(ck['actor']);   a_gxy.eval()
c_gxy = CriticGXY();  c_gxy.load_state_dict(ck['critic1']); c_gxy.eval()
data_gxy = rollout(a_gxy, c_gxy)

print(f"\nBest reps — MLP:{r_mlp}  GShares:{r_gs}  GXY:{r_gxy}")

# ── Figure: 2 rows × 3 cols ───────────────────────────────────────────────────
# Row 0: MLP action | GShares action | GShares G
# Row 1: GXY action | GXY G_actor   | GXY G_critic
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.subplots_adjust(hspace=0.42, wspace=0.38, top=0.93, bottom=0.07, left=0.06, right=0.97)
fig.suptitle("PC1 vs PC2 per direction  (scatter + Gaussian ellipses: 1σ solid / 2σ dashed)",
             fontsize=12, fontweight='bold')

def get_arrays(data, key):
    return [np.concatenate(data[th][key]) for th in THETAS]

# Row 0
draw_panel(axes[0,0], get_arrays(data_mlp, 'action'), LABELS, COLORS, "MLP — action space")
draw_panel(axes[0,1], get_arrays(data_gs,  'action'), LABELS, COLORS, "GShares — action space")
draw_panel(axes[0,2], get_arrays(data_gs,  'g_actor'), LABELS, COLORS, "GShares — G space")

# Row 1
draw_panel(axes[1,0], get_arrays(data_gxy, 'action'),   LABELS, COLORS, "GXY — action space")
draw_panel(axes[1,1], get_arrays(data_gxy, 'g_actor'),  LABELS, COLORS, "GXY — G actor space")
draw_panel(axes[1,2], get_arrays(data_gxy, 'g_critic'), LABELS, COLORS, "GXY — G critic space")

fig.savefig("pc_distributions_3models.png", dpi=150)
fig.savefig("pc_distributions_3models.pdf")
plt.close(fig)
print("Saved pc_distributions_3models.png/.pdf")
