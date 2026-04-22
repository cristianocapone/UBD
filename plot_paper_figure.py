"""
Paper-ready figure: 3 model rows × (reward | action PC | G PC ...).
Reward column spans all rows (all 3 curves, chunked avg ±std, 5 reps).
Row 0 – MLP:     action PC
Row 1 – GXY:     action PC | G_actor PC | G_critic PC
Row 2 – GShares: action PC | G PC
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
import mujoco
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.size':         9,
    'axes.titlesize':    9,
    'axes.labelsize':    9,
    'xtick.labelsize':   8,
    'ytick.labelsize':   8,
    'legend.fontsize':   8,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.linewidth':    0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'lines.linewidth':   1.4,
    'figure.dpi':        150,
})

MODEL_COLORS = {'MLP': '#1f77b4', 'MLP large': '#17becf', 'GXY': '#d62728', 'GShares': '#9467bd'}
DIR_COLORS   = ['#2ca02c', '#ff7f0e', '#1f77b4']    # 0°, +45°, -45°
DIR_LABELS   = ['0°', '+45°', '−45°']
THETAS       = [0.0, np.pi/4, -np.pi/4]

# ── Architectures ─────────────────────────────────────────────────────────────
class ActorMLP(nn.Module):
    def __init__(self, obs_dim=39, act_dim=12, h=256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, h); self.l2 = nn.Linear(h, h)
        self.mean_layer = nn.Linear(h, act_dim)
        self.log_std_layer = nn.Linear(h, act_dim)
    def forward(self, obs):
        x = F.relu(self.l1(obs)); return self.mean_layer(F.relu(self.l2(x)))
    def get_action(self, ot):
        with torch.no_grad(): return self(ot).squeeze().numpy()
    def get_feature(self, ot, _=None): return self.get_action(ot)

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
    def get_action(self, ot):
        with torch.no_grad():
            m, s, _ = self(ot)
            return (0.863 * torch.tanh(torch.distributions.Normal(m, s).rsample())).squeeze().numpy()
    def get_feature(self, ot, _=None):
        with torch.no_grad(): _, _, g = self(ot); return g.squeeze().numpy()

ActorGShares = ActorGXY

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
    def get_feature(self, ot, at):
        with torch.no_grad(): _, g = self(ot, at); return g.squeeze().numpy()

# ── Helpers ───────────────────────────────────────────────────────────────────
def best_rep(prefix, suffix, n=5):
    best, br = 0, -np.inf
    for r in range(n):
        f = Path(f"results_orig/rewards_{prefix}{r}{suffix}.npy")
        if not f.exists(): continue
        v = np.mean(np.load(f)[-500:])
        if v > br: br = v; best = r
    return best

def chunk_avg(arr, chunk=500):
    n = len(arr) // chunk
    chunks = np.array([arr[i*chunk:(i+1)*chunk].mean() for i in range(n)])
    return chunks

def fit_pca_and_proj(arrays):
    """Fit PCA on concatenation of arrays, return projected (N,2) per array."""
    A = np.concatenate(arrays)
    mu = A.mean(0); _, _, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return [((a - mu) @ Vt.T[:, :2]) for a in arrays]

def draw_pc_panel(ax, proj_list, title, xlabel="PC 1", ylabel="PC 2",
                  max_scatter=250, show_legend=True, clip_pct=(1, 99)):
    for pts, label, color in zip(proj_list, DIR_LABELS, DIR_COLORS):
        idx = np.random.choice(len(pts), min(max_scatter, len(pts)), replace=False)
        ax.scatter(pts[idx, 0], pts[idx, 1], color=color, alpha=0.22, s=6, zorder=1,
                   rasterized=True)
        mu2  = pts.mean(0)
        cov  = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]; vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        for ns, (ls, lw, al) in zip([1, 2], [('-', 1.8, 0.95), ('--', 0.9, 0.5)]):
            w, h = 2 * ns * np.sqrt(np.abs(vals))
            ax.add_patch(Ellipse(mu2, w, h, angle=angle,
                                 edgecolor=color, facecolor='none',
                                 lw=lw, alpha=al, ls=ls, zorder=3))
        ax.scatter(*mu2, color=color, s=40, zorder=4, linewidths=0.5, edgecolors='k')
        ax.scatter([], [], color=color, s=20, label=label)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title)
    all_pts = np.concatenate(proj_list)
    lo0, hi0 = np.percentile(all_pts[:, 0], clip_pct[0]), np.percentile(all_pts[:, 0], clip_pct[1])
    lo1, hi1 = np.percentile(all_pts[:, 1], clip_pct[0]), np.percentile(all_pts[:, 1], clip_pct[1])
    px, py = (hi0 - lo0) * 0.28 or 0.4, (hi1 - lo1) * 0.28 or 0.4
    ax.set_xlim(lo0 - px, hi0 + px)
    ax.set_ylim(lo1 - py, hi1 + py)
    ax.tick_params(length=3)
    if show_legend:
        ax.legend(frameon=False, handlelength=0.8, borderpad=0.3,
                  loc='best', markerscale=1.2)

# ── Rollout collection ────────────────────────────────────────────────────────
mj = mujoco.MjModel.from_xml_path("unitree_go1_custom_2/scene.xml")
d  = mujoco.MjData(mj)
N  = 15

def rollout(actor, critic=None):
    out = {th: {'action': [], 'g_actor': [], 'g_critic': []} for th in THETAS}
    for theta in THETAS:
        cd = np.array([np.cos(theta), np.sin(theta)])
        for trial in range(N):
            mujoco.mj_resetData(mj, d)
            obs = np.concatenate((d.qpos, d.qvel))
            a_buf, ga_buf, gc_buf = [], [], []
            for _ in range(3000):
                obs_d = np.concatenate([obs, cd])
                ot = torch.tensor(obs_d, dtype=torch.float32).unsqueeze(0)
                action = actor.get_action(ot)
                at = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
                a_buf.append(action)
                if hasattr(actor, 'get_feature') and not isinstance(actor, ActorMLP):
                    ga_buf.append(actor.get_feature(ot))
                if critic is not None:
                    gc_buf.append(critic.get_feature(ot, at))
                d.ctrl[:] = action; mujoco.mj_step(mj, d)
                e = Rot.from_quat([d.qpos[4],d.qpos[5],d.qpos[6],d.qpos[3]]).as_euler('xyz',degrees=True)
                if abs(e[1])>15 or abs(e[0])>15 or abs(e[2])>90 or d.qpos[2]<0.2: break
                obs = np.concatenate((d.qpos, d.qvel))
            out[theta]['action'].append(np.array(a_buf))
            if ga_buf: out[theta]['g_actor'].append(np.array(ga_buf))
            if gc_buf: out[theta]['g_critic'].append(np.array(gc_buf))
            print(f"  {np.degrees(theta):.0f}° trial {trial}: {len(a_buf)} steps")
    return out

print("=== MLP ===")
r_mlp = best_rep("mlp_rep", "")
ck = torch.load(f"models/sac_dog_mlp_rep{r_mlp}.pth", map_location="cpu", weights_only=False)
a_mlp = ActorMLP(); a_mlp.load_state_dict(ck['actor']); a_mlp.eval()
data_mlp = rollout(a_mlp)

print("\n=== GXY ===")
r_gxy = best_rep("5reps_rep", "_ng4")
ck = torch.load(f"models/sac_dog_5reps_rep{r_gxy}.pth", map_location="cpu", weights_only=False)
a_gxy = ActorGXY();  a_gxy.load_state_dict(ck['actor']);   a_gxy.eval()
c_gxy = CriticGXY(); c_gxy.load_state_dict(ck['critic1']); c_gxy.eval()
data_gxy = rollout(a_gxy, c_gxy)

print("\n=== GShares ===")
r_gs = best_rep("sharedG_rep", "_ng4")
ck = torch.load(f"models/sac_dog_sharedG_rep{r_gs}.pth", map_location="cpu", weights_only=False)
a_gs = ActorGShares(); a_gs.load_state_dict(ck['actor']); a_gs.eval()
data_gs = rollout(a_gs)

print(f"\nBest reps — MLP:{r_mlp}  GXY:{r_gxy}  GShares:{r_gs}")

def get_arrays(data, key):
    return [np.concatenate(data[th][key]) for th in THETAS]

# ── Reward curves (chunked, all reps) ─────────────────────────────────────────
rew_cfg = [
    ("MLP",       "mlp_rep",       "",      MODEL_COLORS['MLP']),
    ("MLP large", "mlp_large_rep", "",      MODEL_COLORS['MLP large']),
    ("GXY",       "5reps_rep",     "_ng4",  MODEL_COLORS['GXY']),
    ("GShares",   "sharedG_rep",   "_ng4",  MODEL_COLORS['GShares']),
]
CHUNK = 1000
rew_curves = {}
for name, prefix, suffix, _ in rew_cfg:
    mats = []
    for rep in range(5):
        f = Path(f"results_orig/rewards_{prefix}{rep}{suffix}.npy")
        if f.exists():
            mats.append(chunk_avg(np.load(f), CHUNK))
    if mats:
        ml = min(len(m) for m in mats)
        rew_curves[name] = np.stack([m[:ml] for m in mats])

# ── Build figure ──────────────────────────────────────────────────────────────
# Layout: 4 rows × 4 cols
#   row 0        : reward (spans all 4 cols) — short height
#   row 1 (MLP)  : action [col 0], padding [col 1,2,3]
#   row 2 (GXY)  : action [col 0], G_actor [col 1], G_critic [col 2], pad [col 3]
#   row 3 (GS)   : action [col 0], G [col 1], padding [col 2,3]
fig = plt.figure(figsize=(14, 11))
gs_main = gridspec.GridSpec(
    4, 4, figure=fig,
    left=0.07, right=0.97, top=0.94, bottom=0.07,
    hspace=0.58, wspace=0.42,
    height_ratios=[0.7, 1, 1, 1],
)

# Reward row — single panel width (col 0)
ax_rew = fig.add_subplot(gs_main[0, 0])

# MLP row
ax_mlp_act = fig.add_subplot(gs_main[1, 0])

# GXY row
ax_gxy_act  = fig.add_subplot(gs_main[2, 0])
ax_gxy_ga   = fig.add_subplot(gs_main[2, 1])
ax_gxy_gc   = fig.add_subplot(gs_main[2, 2])

# GShares row
ax_gs_act = fig.add_subplot(gs_main[3, 0])
ax_gs_g   = fig.add_subplot(gs_main[3, 1])

# ── Reward panel ──────────────────────────────────────────────────────────────
for name, _, _, color in rew_cfg:
    mat = rew_curves.get(name)
    if mat is None: continue
    ep = (np.arange(mat.shape[1]) + 0.5) * CHUNK
    med = np.median(mat, 0)
    p25, p75 = np.percentile(mat, 25, 0), np.percentile(mat, 75, 0)
    ax_rew.plot(ep, med, color=color, lw=1.8, label=name)
    ax_rew.fill_between(ep, p25, p75, color=color, alpha=0.18)

ax_rew.set_xlabel("Episode")
ax_rew.set_ylabel(f"Reward (chunk avg, {CHUNK} ep)")
ax_rew.set_title("Learning curves — median ± IQR (5 reps)", pad=4)
ax_rew.legend(frameon=False, loc='upper left', ncol=2)
ax_rew.tick_params(length=3)
ax_rew.set_xlim(left=0)

# ── PC panels ─────────────────────────────────────────────────────────────────
# MLP
proj_mlp_act = fit_pca_and_proj(get_arrays(data_mlp, 'action'))
draw_pc_panel(ax_mlp_act, proj_mlp_act, "MLP — action")

# GXY
proj_gxy_act = fit_pca_and_proj(get_arrays(data_gxy, 'action'))
proj_gxy_ga  = fit_pca_and_proj(get_arrays(data_gxy, 'g_actor'))
proj_gxy_gc  = fit_pca_and_proj(get_arrays(data_gxy, 'g_critic'))
draw_pc_panel(ax_gxy_act, proj_gxy_act, "GXY — action",   show_legend=False)
draw_pc_panel(ax_gxy_ga,  proj_gxy_ga,  "GXY — $G$ actor", show_legend=False)
draw_pc_panel(ax_gxy_gc,  proj_gxy_gc,  "GXY — $G$ critic", clip_pct=(5, 95))

# GShares
proj_gs_act = fit_pca_and_proj(get_arrays(data_gs, 'action'))
proj_gs_g   = fit_pca_and_proj(get_arrays(data_gs, 'g_actor'))
draw_pc_panel(ax_gs_act, proj_gs_act, "GShares — action", show_legend=False)
draw_pc_panel(ax_gs_g,   proj_gs_g,   "GShares — $G$")

# ── Row labels ────────────────────────────────────────────────────────────────
for leftmost, label in zip([ax_mlp_act, ax_gxy_act, ax_gs_act], ['MLP', 'GXY', 'GShares']):
    leftmost.annotate(label, xy=(-0.28, 0.5), xycoords='axes fraction',
                      fontsize=10, fontweight='bold', va='center', ha='right',
                      rotation=90)

fig.suptitle(
    "PC analysis of actions and gating variables per locomotion direction",
    fontsize=10, fontweight='bold', y=0.97
)

fig.savefig("paper_figure.png", dpi=200, bbox_inches='tight')
fig.savefig("paper_figure.pdf", bbox_inches='tight')
plt.close(fig)
print("Saved paper_figure.png/.pdf")
