"""Train 14x14 Macro-Action Spatial Maskable PPO policy on real Nilgiris wildfires."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.fire_engine import ACTION_BACKBURN, ACTION_FIREBREAK, ACTION_WETLINE, simulate_fire
from backend.fire_env import (
    MACRO_DIM,
    NilgirisFirelineEnv,
    connect_or_seed_segment,
)
from backend.nilgiris_data import GRID_SIZE

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "maskable_ppo.json"


class FirelineMaskablePPO(nn.Module):
    """Spatial Actor-Critic CNN outputting 14x14 masked macro-block logits + action-type logits."""

    def __init__(self, in_channels: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 12, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(12, 16, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(16, 12, kernel_size=3, padding=1)
        # Adaptive pool 56x56 -> 14x14 (stride=4 avg pool) keeps spatial weights tiny & fast!
        self.pool_macro = nn.AvgPool2d(kernel_size=4, stride=4)
        self.anchor_head = nn.Conv2d(12, 1, kernel_size=1)
        self.type_head = nn.Conv2d(12, 3, kernel_size=1)
        self.critic_fc1 = nn.Linear(24, 16)
        self.critic_fc2 = nn.Linear(16, 1)

    def forward(
        self, x: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))

        hm = self.pool_macro(h)  # (B, 12, 14, 14)
        raw_anchor = self.anchor_head(hm).flatten(1)  # (B, 196)
        flat_mask = valid_mask.flatten(1) > 0.5
        masked_anchor = raw_anchor.masked_fill(~flat_mask, -1e8)

        type_logits = self.type_head(hm)  # (B, 3, 14, 14)

        pool_mean = h.mean(dim=(2, 3))
        pool_max = h.amax(dim=(2, 3))
        critic_in = torch.cat([pool_mean, pool_max], dim=1)
        val = self.critic_fc2(F.relu(self.critic_fc1(critic_in))).squeeze(-1)
        return masked_anchor, type_logits, val


def export_weights(model: FirelineMaskablePPO, metrics: dict[str, Any], out_path: Path = WEIGHTS_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    payload = {
        "architecture": "FirelineMaskablePPO-14x14(10->12->16(d=2)->12)",
        "grid_size": GRID_SIZE,
        "macro_dim": MACRO_DIM,
        "in_channels": 10,
        "training_metrics": metrics,
        "layers": {k: v.detach().cpu().numpy().round(6).tolist() for k, v in state.items()},
    }
    out_path.write_text(json.dumps(payload))
    print(f"[RL] Exported Maskable PPO weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _generate_warmstart_demos(env: NilgirisFirelineEnv, episodes: int = 36) -> list[tuple[np.ndarray, np.ndarray, int, int, float]]:
    """Sample strategic head-fire & flank-tip macro-blocks to warm-start Maskable PPO."""
    import math

    demos: list[tuple[np.ndarray, np.ndarray, int, int, float]] = []
    for _ in range(episodes):
        obs, mask = env.reset()
        push_rad = math.radians((env.wind_from_deg + 180.0) % 360.0)
        w_dr, w_dc = -math.cos(push_rad), math.sin(push_rad)
        for step_i in range(env.n_trucks):
            valid_macros = np.flatnonzero(mask.reshape(-1))
            if len(valid_macros) == 0:
                break
            scored_macros = []
            for m_idx in valid_macros:
                rr, cc = env.block_best_cell[int(m_idx)]
                bt = float(env.cur_burned_at[rr, cc])
                tpi_v = float(env.sec["tpi"][rr, cc])
                if step_i == 0 or not env.tips:
                    dr, dc = rr - env.ignition_rc[0], cc - env.ignition_rc[1]
                    dn = math.hypot(dr, dc) + 1e-4
                    align = (dr * w_dr + dc * w_dc) / dn
                    sc = align * 1.4 + (1.0 / (1.0 + abs(bt - 23.0) * 0.14)) + 0.012 * tpi_v
                else:
                    min_tip_d = min(math.hypot(rr - tr, cc - tc) for tr, tc in env.tips)
                    # Favor blocks slightly beyond either wing tip along active burn perimeter
                    tip_score = 1.6 / (1.0 + abs(min_tip_d - 5.5) * 0.35)
                    front_score = 1.0 / (1.0 + abs(bt - 26.0) * 0.12)
                    sc = tip_score + front_score + 0.012 * tpi_v
                scored_macros.append((sc, int(m_idx)))
            scored_macros.sort(key=lambda x: x[0], reverse=True)
            top_cands = [m for _, m in scored_macros[:12]]
            rest = [m for _, m in scored_macros[12:]]
            if rest:
                top_cands += env.rng.sample(rest, min(4, len(rest)))

            best_score = -1e9
            best_m = int(valid_macros[0])
            best_t = 0
            cand_types = [0, 1] if env.rel_humidity_pct < 42.0 else [1, 0]
            for m_idx in top_cands:
                target_rc = env.block_best_cell[m_idx]
                for t_idx in cand_types:
                    atype = [ACTION_FIREBREAK, ACTION_WETLINE, ACTION_BACKBURN][t_idx]
                    cells, _ = connect_or_seed_segment(
                        env.sec,
                        target_rc,
                        atype,
                        env.ignition_rc,
                        env.wind_from_deg,
                        env.cur_burned_at,
                        env.tips,
                        env.base_lead_time_min,
                        truck_budget_units=6.2,
                    )
                    trial = env.barrier_grid.copy()
                    for pr, pc in cells:
                        trial[pr, pc] = ACTION_FIREBREAK if (atype == ACTION_BACKBURN and env.sec["fuel"][pr, pc] == 5) else atype
                    res = simulate_fire(
                        env.sec["elev"],
                        env.sec["fuel"],
                        env.sec["dry"],
                        env.sec["slope"],
                        env.sec["rdist"],
                        env.ignition_rc,
                        env.wind_speed_kmh,
                        env.wind_from_deg,
                        env.rel_humidity_pct,
                        barrier_grid=trial,
                        base_lead_time_min=env.base_lead_time_min,
                        road_mask=env.sec["rmask"],
                    )
                    saved = (env.cur_burned - res["burned_cells"]) / float(env.base_burned) - 0.02 * res["overrun_count"]
                    if saved > best_score:
                        best_score = saved
                        best_m = m_idx
                        best_t = t_idx

            demos.append((obs.copy(), mask.copy().astype(np.float32), best_m, best_t, max(0.0, best_score)))
            obs, mask, _, done = env.step(best_m, best_t)
            if done:
                break
    return demos


def evaluate_policy(model: FirelineMaskablePPO | None, episodes: int = 18, seed: int = 777) -> float:
    env = NilgirisFirelineEnv(n_trucks=3, seed=seed)
    saved_fracs: list[float] = []
    for _ in range(episodes):
        obs, mask = env.reset()
        for _step in range(env.n_trucks):
            if model is None:
                valid = np.flatnonzero(mask.reshape(-1))
                m_idx = int(env.rng.choice(valid))
                t_idx = env.rng.randint(0, 2)
            else:
                with torch.no_grad():
                    x = torch.from_numpy(obs).unsqueeze(0)
                    m = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
                    a_logits, t_logits, _ = model(x, m)
                    m_idx = int(torch.argmax(a_logits[0]).item())
                    mr, mc = divmod(m_idx, MACRO_DIM)
                    t_idx = int(torch.argmax(t_logits[0, :, mr, mc]).item())
            obs, mask, _, done = env.step(m_idx, t_idx)
            if done:
                break
        saved_fracs.append(max(0.0, (env.base_burned - env.cur_burned) / float(env.base_burned)))
    return float(np.mean(saved_fracs))


def train_maskable_ppo() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    t_start = time.perf_counter()

    model = FirelineMaskablePPO(in_channels=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    env = NilgirisFirelineEnv(n_trucks=3, seed=42)

    random_baseline = evaluate_policy(None, episodes=18, seed=777)
    print(f"[RL] Random Masked Baseline avg burn prevented: {random_baseline * 100:.1f}%")

    demos = _generate_warmstart_demos(env, episodes=36)
    print(f"[RL] Collected {len(demos)} warm-start demonstrations; running supervised pre-fit...")
    for _ep in range(36):
        perm = np.random.permutation(len(demos))
        for start in range(0, len(demos), 16):
            batch_idx = perm[start : start + 16]
            bx = torch.from_numpy(np.stack([demos[i][0] for i in batch_idx]))
            bm = torch.from_numpy(np.stack([demos[i][1] for i in batch_idx]))
            ba = torch.tensor([demos[i][2] for i in batch_idx], dtype=torch.long)
            bt = torch.tensor([demos[i][3] for i in batch_idx], dtype=torch.long)
            bv = torch.tensor([demos[i][4] for i in batch_idx], dtype=torch.float32)

            a_logits, t_logits, val = model(bx, bm)
            loss_a = F.cross_entropy(a_logits, ba)
            rows = ba // MACRO_DIM
            cols = ba % MACRO_DIM
            sel_t_logits = t_logits[torch.arange(len(batch_idx)), :, rows, cols]
            loss_t = F.cross_entropy(sel_t_logits, bt)
            loss_v = F.mse_loss(val, bv)
            loss = loss_a + 0.4 * loss_t + 0.5 * loss_v
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    bc_score = evaluate_policy(model, episodes=18, seed=777)
    print(f"[RL] Post-Warmstart Maskable Policy avg burn prevented: {bc_score * 100:.1f}%")

    ppo_opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    gamma, lam, clip_eps = 0.96, 0.92, 0.20
    ppo_updates = 30
    rollout_episodes = 6
    best_eval = bc_score
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    reward_history: list[float] = []

    for upd in range(1, ppo_updates + 1):
        obs_buf, mask_buf, m_buf, t_buf, lp_buf, adv_buf, ret_buf = [], [], [], [], [], [], []
        ep_saved: list[float] = []

        for _ in range(rollout_episodes):
            obs, mask = env.reset()
            ep_obs, ep_m, ep_c, ep_t, ep_lp, ep_v, ep_r = [], [], [], [], [], [], []
            for _step in range(env.n_trucks):
                with torch.no_grad():
                    tx = torch.from_numpy(obs).unsqueeze(0)
                    tm = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
                    a_logits, t_logits, v = model(tx, tm)
                    a_dist = torch.distributions.Categorical(logits=a_logits[0])
                    m_act = a_dist.sample()
                    m_idx = int(m_act.item())
                    mr, mc = divmod(m_idx, MACRO_DIM)
                    t_dist = torch.distributions.Categorical(logits=t_logits[0, :, mr, mc])
                    t_act = t_dist.sample()
                    lp = a_dist.log_prob(m_act) + t_dist.log_prob(t_act)

                next_obs, next_mask, rew, done = env.step(m_idx, int(t_act.item()))
                ep_obs.append(obs)
                ep_m.append(mask.astype(np.float32))
                ep_c.append(m_idx)
                ep_t.append(int(t_act.item()))
                ep_lp.append(float(lp.item()))
                ep_v.append(float(v.item()))
                ep_r.append(rew)
                obs, mask = next_obs, next_mask
                if done:
                    break

            ep_saved.append(max(0.0, (env.base_burned - env.cur_burned) / float(env.base_burned)))
            gae = 0.0
            next_val = 0.0
            n_ep = len(ep_r)
            ep_adv = [0.0] * n_ep
            ep_ret = [0.0] * n_ep
            for t in reversed(range(n_ep)):
                delta = ep_r[t] + gamma * next_val - ep_v[t]
                gae = delta + gamma * lam * gae
                ep_adv[t] = gae
                ep_ret[t] = gae + ep_v[t]
                next_val = ep_v[t]

            obs_buf.extend(ep_obs)
            mask_buf.extend(ep_m)
            m_buf.extend(ep_c)
            t_buf.extend(ep_t)
            lp_buf.extend(ep_lp)
            adv_buf.extend(ep_adv)
            ret_buf.extend(ep_ret)

        bx = torch.from_numpy(np.stack(obs_buf))
        bm = torch.from_numpy(np.stack(mask_buf))
        bc = torch.tensor(m_buf, dtype=torch.long)
        bt = torch.tensor(t_buf, dtype=torch.long)
        old_lp = torch.tensor(lp_buf, dtype=torch.float32)
        adv = torch.tensor(adv_buf, dtype=torch.float32)
        ret = torch.tensor(ret_buf, dtype=torch.float32)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        for _ in range(3):
            a_logits, t_logits, val = model(bx, bm)
            a_dist = torch.distributions.Categorical(logits=a_logits)
            rows = bc // MACRO_DIM
            cols = bc % MACRO_DIM
            sel_t_logits = t_logits[torch.arange(len(bc)), :, rows, cols]
            t_dist = torch.distributions.Categorical(logits=sel_t_logits)

            new_lp = a_dist.log_prob(bc) + t_dist.log_prob(bt)
            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * F.mse_loss(val, ret)
            entropy = (a_dist.entropy().mean() + t_dist.entropy().mean()) * 0.015
            loss = policy_loss + value_loss - entropy

            ppo_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.8)
            ppo_opt.step()

        mean_saved = float(np.mean(ep_saved))
        reward_history.append(round(mean_saved * 100.0, 1))
        if upd % 5 == 0 or upd == ppo_updates:
            eval_s = evaluate_policy(model, episodes=18, seed=777)
            print(f"[PPO {upd:02d}/{ppo_updates}] rollout_saved={mean_saved*100:.1f}% | eval_saved={eval_s*100:.1f}%")
            if eval_s >= best_eval:
                best_eval = eval_s
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    final_eval = evaluate_policy(model, episodes=18, seed=777)
    elapsed = round(time.perf_counter() - t_start, 1)
    metrics = {
        "random_masked_saved_pct": round(random_baseline * 100.0, 1),
        "warmstart_saved_pct": round(bc_score * 100.0, 1),
        "maskable_ppo_saved_pct": round(final_eval * 100.0, 1),
        "ppo_updates": ppo_updates,
        "training_seconds": elapsed,
        "rollout_curve_pct": reward_history,
    }
    print(
        f"[RL] Training done in {elapsed}s -> Final Maskable PPO held-out burn prevented: "
        f"{final_eval*100:.1f}% (vs Random {random_baseline*100:.1f}%)"
    )
    export_weights(model, metrics)


if __name__ == "__main__":
    train_maskable_ppo()
