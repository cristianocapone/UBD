"""
SAC MLP Large (3-hidden-layer critic, parameter-matched to GXY).
Each episode: 3000 steps, direction resampled every 500 steps from {-45, 0, +45} degrees.
Rewards and thetas recorded per 500-step segment (enables per-direction analysis).
5 repetitions x 20 000 episodes. No video rendering.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import trange
from collections import deque
import random
from pathlib import Path
import mujoco
from scipy.spatial.transform import Rotation as R

SCRIPT_DIR = Path(__file__).parent
model_dir  = SCRIPT_DIR.parent / "unitree_go1_custom_2"
model_xml  = model_dir / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(model_xml))
data  = mujoco.MjData(model)

obs_dim   = model.nq + model.nv + 2
act_dim   = model.nu
act_limit = model.actuator_ctrlrange[0, 1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"obs_dim={obs_dim}, act_dim={act_dim}, act_limit={act_limit}")

LOG_STD_MIN = -2
LOG_STD_MAX = 2

DIRECTION_ANGLES          = [-np.pi/4, 0.0, np.pi/4]
DIR_LABELS                = ["-45°", "0°", "+45°"]
DIR_COLORS                = ["tab:blue", "tab:green", "tab:red"]
DIRECTION_CHANGE_INTERVAL = 500


def rolling_mean(values, window=20):
    out = []
    for i in range(len(values)):
        out.append(np.mean(values[max(0, i - window + 1): i + 1]))
    return np.array(out)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_layer    = nn.Linear(hidden_dim, act_dim)
        self.log_std_layer = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs):
        x = F.relu(self.l1(obs))
        x = F.relu(self.l2(x))
        mean    = self.mean_layer(x)
        log_std = torch.clamp(self.log_std_layer(x), min=LOG_STD_MIN, max=LOG_STD_MAX)
        return mean, torch.exp(log_std)

    def sample(self, obs):
        mean, std = self(obs)
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        al  = torch.tensor(act_limit, dtype=torch.float32, device=obs.device)
        action   = al * y_t
        log_prob = normal.log_prob(x_t) - torch.log(al * (1 - y_t.pow(2)) + 1e-6)
        return action, log_prob.sum(1)


class Critic(nn.Module):
    """3 hidden layers to match GXY parameter count (~372k vs 380k)."""
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, hidden_dim)
        self.l4 = nn.Linear(hidden_dim, 1)

    def forward(self, obs, act):
        x = F.relu(self.l1(torch.cat([obs, act], dim=-1)))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        return self.l4(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, size=int(1e6)):
        self.buffer = deque(maxlen=size)

    def add(self, obs, act, rew, next_obs, done):
        self.buffer.append((obs, act, rew, next_obs, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, act, rew, next_obs, done = map(np.stack, zip(*batch))
        to = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        return to(obs), to(act), to(rew), to(next_obs), to(done)


target_entropy   = -act_dim
episode_duration = 1500
NUM_REPETITIONS  = 5
NUM_ITERATIONS   = 50000


def update(buffer, actor, critic1, critic2, target_critic1, target_critic2,
           actor_opt, critic1_opt, critic2_opt, log_alpha, alpha_opt, sample_size):
    obs, act, rew, next_obs, done = buffer.sample(sample_size)
    with torch.no_grad():
        na, nlp = actor.sample(next_obs)
        qt = torch.min(target_critic1(next_obs, na), target_critic2(next_obs, na))
        y  = rew + 0.99 * (1 - done) * (qt - torch.exp(log_alpha) * nlp)

    for crit, opt in [(critic1, critic1_opt), (critic2, critic2_opt)]:
        loss = F.mse_loss(crit(obs, act), y)
        opt.zero_grad(); loss.backward(); opt.step()

    new_act, logp = actor.sample(obs)
    qp = torch.min(critic1(obs, new_act), critic2(obs, new_act))
    actor_loss = (torch.exp(log_alpha) * logp - qp).mean()
    actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()

    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_opt.zero_grad(); alpha_loss.backward(); alpha_opt.step()

    tau = 0.005
    for tp, p in zip(target_critic1.parameters(), critic1.parameters()):
        tp.data.copy_((1 - tau) * tp.data + tau * p.data)
    for tp, p in zip(target_critic2.parameters(), critic2.parameters()):
        tp.data.copy_((1 - tau) * tp.data + tau * p.data)


def save_plot(repetition, iteration, BUFFER_SIZE, REWARDS, THETAS):
    rewards_arr = np.array(REWARDS)
    thetas_arr  = np.array(THETAS)
    frames_arr  = np.array(BUFFER_SIZE)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(frames_arr, rolling_mean(rewards_arr, 100), color='black', lw=1.5)
    ax.set_xlabel("Total frames")
    ax.set_ylabel("Avg segment reward (rolling 100)")
    ax.set_title("MLP Large — Overall")

    ax = axes[1]
    for theta, label, color in zip(DIRECTION_ANGLES, DIR_LABELS, DIR_COLORS):
        mask = np.isclose(thetas_arr, theta)
        if mask.sum() == 0:
            continue
        ax.plot(frames_arr[mask], rolling_mean(rewards_arr[mask], 20),
                color=color, label=label, lw=1.2)
    ax.set_xlabel("Total frames")
    ax.set_ylabel("Avg segment reward (rolling 20 per dir)")
    ax.set_title("MLP Large — Per Direction")
    ax.legend(fontsize='small')

    plt.tight_layout()
    plt.savefig(SCRIPT_DIR / f"plots/mlp_large_rep{repetition}_iter{iteration}.png", dpi=100)
    plt.close()


for repetition in range(NUM_REPETITIONS):
    print(f"\n{'='*60}\nREPETITION {repetition + 1} / {NUM_REPETITIONS}  [MLP Large]\n{'='*60}")

    actor          = Actor(obs_dim, act_dim).to(device)
    critic1        = Critic(obs_dim, act_dim).to(device)
    critic2        = Critic(obs_dim, act_dim).to(device)
    target_critic1 = Critic(obs_dim, act_dim).to(device)
    target_critic2 = Critic(obs_dim, act_dim).to(device)
    target_critic1.load_state_dict(critic1.state_dict())
    target_critic2.load_state_dict(critic2.state_dict())

    actor_opt   = torch.optim.Adam(actor.parameters(),   lr=3e-4)
    critic1_opt = torch.optim.Adam(critic1.parameters(), lr=3e-4)
    critic2_opt = torch.optim.Adam(critic2.parameters(), lr=3e-4)
    log_alpha   = torch.tensor(0.0, requires_grad=True, device=device)
    alpha_opt   = torch.optim.Adam([log_alpha], lr=3e-4)

    buf = ReplayBuffer()
    REWARDS, BUFFER_SIZE, THETAS = [], [], []
    tot_frames = 0

    for iteration in trange(NUM_ITERATIONS):
        mujoco.mj_resetData(model, data)
        obs   = np.concatenate((data.qpos, data.qvel))
        done  = False

        theta   = random.choice(DIRECTION_ANGLES)
        cur_dir = np.array([np.cos(theta), np.sin(theta)])
        seg_r   = 0.0

        for t in range(episode_duration):
            if t > 0 and t % DIRECTION_CHANGE_INTERVAL == 0:
                REWARDS.append(seg_r)
                BUFFER_SIZE.append(tot_frames)
                THETAS.append(theta)
                seg_r   = 0.0
                theta   = random.choice(DIRECTION_ANGLES)
                cur_dir = np.array([np.cos(theta), np.sin(theta)])

            tot_frames += 1
            obs_d = np.concatenate([obs, cur_dir])
            obs_t = torch.tensor(obs_d, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                action, _ = actor.sample(obs_t)
                action = action.squeeze().cpu().numpy()

            data.ctrl[:] = action
            mujoco.mj_step(model, data)

            rot   = R.from_quat([data.qpos[4], data.qpos[5], data.qpos[6], data.qpos[3]])
            euler = rot.as_euler('xyz', degrees=True)
            if abs(euler[1]) > 15 or abs(euler[0]) > 15 or abs(euler[2]) > 90 or data.qpos[2] < 0.2:
                done = True

            reward     = data.qvel[0] * np.cos(theta) + data.qvel[1] * np.sin(theta)
            next_obs   = np.concatenate((data.qpos, data.qvel))
            next_obs_d = np.concatenate([next_obs, cur_dir])
            buf.add(obs_d, action, reward, next_obs_d, done)
            obs    = next_obs
            seg_r += reward
            if done:
                break

        REWARDS.append(seg_r)
        BUFFER_SIZE.append(tot_frames)
        THETAS.append(theta)

        for _ in range(20):
            if len(buf.buffer) >= 256:
                update(buf, actor, critic1, critic2, target_critic1, target_critic2,
                       actor_opt, critic1_opt, critic2_opt, log_alpha, alpha_opt,
                       min(256, len(buf.buffer)))

        if iteration % 100 == 99 and iteration > 0:
            avg = np.mean(REWARDS[-300:])
            print(f"Rep {repetition} | Iter {iteration} | Segment reward avg: {avg:.2f}")
            save_plot(repetition, iteration, BUFFER_SIZE, REWARDS, THETAS)

            tag = f"mlp_large_rep{repetition}"
            np.save(SCRIPT_DIR / f"rewards_{tag}.npy",     np.array(REWARDS))
            np.save(SCRIPT_DIR / f"buffer_size_{tag}.npy", np.array(BUFFER_SIZE))
            np.save(SCRIPT_DIR / f"thetas_{tag}.npy",      np.array(THETAS))

            torch.save({'actor':   actor.state_dict(),
                        'critic1': critic1.state_dict(),
                        'critic2': critic2.state_dict()},
                       SCRIPT_DIR / f"models/mlp_large_rep{repetition}_iter{iteration}.pth")

    torch.save({'actor':   actor.state_dict(),
                'critic1': critic1.state_dict(),
                'critic2': critic2.state_dict()},
               SCRIPT_DIR / f"models/mlp_large_rep{repetition}_FINAL.pth")
    np.save(SCRIPT_DIR / f"rewards_mlp_large_rep{repetition}.npy",     np.array(REWARDS))
    np.save(SCRIPT_DIR / f"buffer_size_mlp_large_rep{repetition}.npy", np.array(BUFFER_SIZE))
    np.save(SCRIPT_DIR / f"thetas_mlp_large_rep{repetition}.npy",      np.array(THETAS))
    print(f"Repetition {repetition} done. Final segment reward avg: {np.mean(REWARDS[-300:]):.2f}")

print("All MLP Large repetitions complete.")
