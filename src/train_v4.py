import os
import csv
import json
import glob
import time
import random
import argparse
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.sumo_env import KairosGraphEnv
from src.model.unified_policy import UnifiedTrafficActorCritic


VAL_HOLDOUT = ("train_osm_pune_camp", "train_09")
VAL_STEPS = 900
VAL_SEEDS = (10_000, 10_001, 10_002)


def _derive_path(save_path: str, suffix: str, new_ext: str = None) -> str:
    root, ext = os.path.splitext(save_path)
    ext = new_ext if new_ext is not None else (ext or ".pt")
    return f"{root}{suffix}{ext}"


def _append_csv(path: str, fieldnames: list, row: dict):
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def get_val_scenarios():
    cands = [
        ("pune_camp", "net/train_osm_pune_camp.net.xml", "demand/train_osm_pune_camp.rou.xml"),
        ("synthetic_09", "net/train_09.net.xml", "demand/train_09.rou.xml"),
    ]
    return [c for c in cands if os.path.exists(c[1]) and os.path.exists(c[2])]


def get_training_scenarios():
    scenarios = []
    for net_path in sorted(glob.glob("net/train_*.net.xml")):
        name = os.path.basename(net_path).replace(".net.xml", "")
        if name in VAL_HOLDOUT:
            continue
        rou_path = os.path.join("demand", f"{name}.rou.xml")
        if os.path.exists(rou_path):
            scenarios.append((name, net_path, rou_path))

    if os.path.exists("net/grid.net.xml"):
        if os.path.exists("demand/flows.rou.xml"):
            scenarios.append(("grid_normal", "net/grid.net.xml", "demand/flows.rou.xml"))
        if os.path.exists("demand/peak.rou.xml"):
            scenarios.append(("grid_peak", "net/grid.net.xml", "demand/peak.rou.xml"))
    return scenarios


def compute_node_gae(rewards_list, values_list, dones_list, next_values, gamma=0.99, gae_lambda=0.95):
    T = len(rewards_list)
    rewards = torch.stack(rewards_list)
    values = torch.stack(values_list)
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_values)

    for t in reversed(range(T)):
        non_term = 1.0 - float(dones_list[t])
        next_val = next_values if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def get_expert_actions(obs_x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    phase_pressures = obs_x[:, 10::6].copy()
    phase_pressures[mask == 0] = -1e9
    return np.argmax(phase_pressures, axis=-1)


def _rollout_worker(task):
    (
        ep_num,
        sc_name,
        net_f,
        rou_f,
        episode_steps,
        stress,
        d_scale,
        ep_seed,
        is_warmup_phase,
        enable_shield,
        model_config,
        state_dict_cpu,
    ) = task

    torch.set_num_threads(1)
    random.seed(ep_seed)
    np.random.seed(ep_seed)
    torch.manual_seed(ep_seed)

    cpu_device = torch.device("cpu")
    worker_model = UnifiedTrafficActorCritic(**model_config).to(cpu_device)
    worker_model.load_state_dict(state_dict_cpu, strict=True)
    worker_model.eval()

    env = KairosGraphEnv(
        net_file=net_f,
        route_file=rou_f,
        max_steps=episode_steps,
        enable_shield=enable_shield,
        stress_mode=stress,
        demand_scale=d_scale,
        seed=ep_seed,
    )

    try:
        obs, info = env.reset(seed=ep_seed)
        edge_index = torch.tensor(info["edge_index"], dtype=torch.long, device=cpu_device)
        edge_attr = torch.tensor(info["edge_attr"], dtype=torch.float32, device=cpu_device)
        hidden = worker_model.init_hidden(env.num_nodes, cpu_device)

        buf_obs_x, buf_masks, buf_hiddens = [], [], []
        buf_actions, buf_expert, buf_logprobs = [], [], []
        buf_values, buf_rewards, buf_dones, buf_next_q = [], [], [], []

        done = False
        terminated = False
        ep_reward_scalar = 0.0

        while not done:
            x_np = obs["node_features"]
            m_np = obs["action_mask"]
            expert_act_np = get_expert_actions(x_np, m_np)

            x_t = torch.tensor(x_np, dtype=torch.float32, device=cpu_device)
            mask_t = torch.tensor(m_np, dtype=torch.bool, device=cpu_device)

            with torch.no_grad():
                action, node_logp, _, node_vals, _, h_next, _ = worker_model.get_action_and_value(
                    x_t, edge_index, edge_attr, mask_t, hidden
                )

            exec_action = expert_act_np if is_warmup_phase else action.numpy()
            next_obs, node_rewards_np, terminated, truncated, _ = env.step(exec_action)
            done = terminated or truncated

            scaled_rewards = torch.tensor(node_rewards_np / 10.0, dtype=torch.float32, device=cpu_device)

            buf_obs_x.append(x_t)
            buf_masks.append(mask_t)
            buf_hiddens.append(hidden.detach())
            buf_actions.append(action)
            buf_expert.append(torch.tensor(expert_act_np, dtype=torch.long, device=cpu_device))
            buf_logprobs.append(node_logp.detach())
            buf_values.append(node_vals.detach())
            buf_rewards.append(scaled_rewards)
            buf_dones.append(terminated)
            buf_next_q.append(
                torch.tensor(next_obs["node_features"][:, 0], dtype=torch.float32, device=cpu_device)
            )

            obs = next_obs
            hidden = h_next
            ep_reward_scalar += float(np.mean(node_rewards_np))

        with torch.no_grad():
            if terminated:
                next_val = torch.zeros(env.num_nodes, dtype=torch.float32, device=cpu_device)
            else:
                x_last = torch.tensor(obs["node_features"], dtype=torch.float32, device=cpu_device)
                m_last = torch.tensor(obs["action_mask"], dtype=torch.bool, device=cpu_device)
                _, next_v_t, _, _ = worker_model.forward(x_last, edge_index, edge_attr, m_last, hidden)
                next_val = next_v_t.detach()

        num_nodes = env.num_nodes
    finally:
        env.close()

    return {
        "ep": ep_num,
        "sc_name": sc_name,
        "num_nodes": num_nodes,
        "d_scale": d_scale,
        "stress": stress,
        "is_warmup": is_warmup_phase,
        "ep_reward": ep_reward_scalar,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "buf_obs_x": buf_obs_x,
        "buf_masks": buf_masks,
        "buf_hiddens": buf_hiddens,
        "buf_actions": buf_actions,
        "buf_expert": buf_expert,
        "buf_logprobs": buf_logprobs,
        "buf_values": buf_values,
        "buf_rewards": buf_rewards,
        "buf_dones": buf_dones,
        "buf_next_q": buf_next_q,
        "next_val": next_val,
    }


def _val_worker(task):
    sc_name, net_f, rou_f, steps, seed, use_expert, enable_shield, model_config, state_dict_cpu = task
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    model = UnifiedTrafficActorCritic(**model_config).to(cpu)
    model.load_state_dict(state_dict_cpu, strict=True)
    model.eval()
    env = KairosGraphEnv(
        net_file=net_f, route_file=rou_f, max_steps=steps,
        enable_shield=enable_shield, stress_mode=False, demand_scale=1.0, seed=seed,
    )
    try:
        obs, info = env.reset(seed=seed)
        ei = torch.tensor(info["edge_index"], dtype=torch.long, device=cpu)
        ea = torch.tensor(info["edge_attr"], dtype=torch.float32, device=cpu)
        hidden = model.init_hidden(env.num_nodes, cpu)
        total, done = 0.0, False
        n_dec = n_diff = 0
        while not done:
            x, m = obs["node_features"], obs["action_mask"]
            if use_expert:
                act = get_expert_actions(x, m)
            else:
                with torch.no_grad():
                    logits, _, _, hidden = model.forward(
                        torch.tensor(x, dtype=torch.float32), ei, ea, torch.tensor(m, dtype=torch.bool), hidden
                    )
                act = logits.argmax(-1).numpy()
                dec_nodes = m.sum(axis=-1) > 1
                if dec_nodes.any():
                    n_diff += int((act[dec_nodes] != get_expert_actions(x, m)[dec_nodes]).sum())
                    n_dec += int(dec_nodes.sum())
            obs, r, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            total += float(np.mean(r))
    finally:
        env.close()
    return sc_name, total, n_diff / max(1, n_dec)


def train(
    total_episodes: int = 300,
    episode_steps: int = 900,
    num_workers: int = 4,
    lr: float = 1.5e-4,
    ppo_epochs: int = 4,
    seq_len: int = 8,
    minibatch_steps: int = 64,
    clip_coef: float = 0.15,
    target_kl: float = 0.03,
    ent_coef: float = 0.008,
    vf_coef: float = 0.5,
    aux_coef: float = 0.25,
    bc_reg_init: float = 0.03,
    delta_l2_coef: float = 0.008,
    save_path: str = "models/kairos_v56.pt",
    resume: bool = False,
    seed: int = 42,
    val_every: int = 12,
    use_gnn: bool = True,
    use_gru: bool = True,
    use_prior: bool = True,
    enable_shield: bool = True,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenarios = get_training_scenarios()
    if not scenarios:
        raise RuntimeError("No training scenarios found in net/ and demand/.")

    model = UnifiedTrafficActorCritic(
        use_gnn=use_gnn,
        use_gru=use_gru,
        use_prior=use_prior,
    ).to(device)
    model_config = model.get_config()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_episodes, eta_min=3e-5)

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    best_path = _derive_path(save_path, "_best")
    cfg_path = _derive_path(save_path, "_config", ".json")
    train_csv = _derive_path(save_path, "_train_log", ".csv")
    val_csv = _derive_path(save_path, "_val_log", ".csv")

    start_ep = 1
    best_val = 0.0 if use_prior else float("-inf")
    reward_history = []

    if resume and os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=True)
        if "model_config" in ckpt:
            model_config = ckpt["model_config"]
            model = UnifiedTrafficActorCritic(**model_config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_episodes, eta_min=3e-5)
            use_gnn = model_config.get("use_gnn", use_gnn)
            use_gru = model_config.get("use_gru", use_gru)
            use_prior = model_config.get("use_prior", use_prior)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        start_ep = ckpt.get("episode", 0) + 1
        best_val = ckpt.get("best_val", best_val)
        try:
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
                scheduler.T_max = max(scheduler.T_max, total_episodes)
        except Exception as ex:
            print(f"[RESUME] optimizer/scheduler state not restored: {ex}")
        print(f"[RESUME] Loaded {save_path} from Episode {start_ep - 1} (best_val={best_val:+.2%})")
    else:
        torch.save({
            "version": "kairos_v56",
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "hidden_dim": model.hidden_dim,
            "episode": 0,
            "best_val": best_val,
            "physics_scale": float(model.physics_scale.item()),
        }, best_path)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({
            "version": "kairos_v56",
            "total_episodes": total_episodes,
            "episode_steps": episode_steps,
            "num_workers": num_workers,
            "lr": lr,
            "ppo_epochs": ppo_epochs,
            "seq_len": seq_len,
            "minibatch_steps": minibatch_steps,
            "clip_coef": clip_coef,
            "target_kl": target_kl,
            "ent_coef": ent_coef,
            "vf_coef": vf_coef,
            "aux_coef": aux_coef,
            "bc_reg_init": bc_reg_init if use_prior else 0.0,
            "delta_l2_coef": delta_l2_coef if use_prior else 0.0,
            "seed": seed,
            "val_every": val_every,
            "enable_shield": enable_shield,
            "model_config": model_config,
            "train_scenarios": [s[0] for s in scenarios],
        }, f, indent=2)

    workers = max(1, min(num_workers, os.cpu_count() or 2))

    if use_prior:
        warmup_episodes = min(24, max(12, int(total_episodes * 0.08)))
        bc_decay_end = warmup_episodes + min(120, max(1, int((total_episodes - warmup_episodes) * 0.40)))
        eff_delta_l2 = delta_l2_coef
    else:
        warmup_episodes = 0
        bc_decay_end = 0
        eff_delta_l2 = 0.0

    chunk_len = max(1, int(seq_len)) if use_gru else 1
    chunks_per_mb = max(1, minibatch_steps // chunk_len)

    print(
        f"[KAIROS V5.6 R-PPO TRAIN] Device: {device} | Workers: {workers} | "
        f"Topologies: {len(scenarios)} | Episodes: {total_episodes} x {episode_steps}s | "
        f"BPTT L={chunk_len} | GNN={int(use_gnn)} GRU={int(use_gru)} Prior={int(use_prior)} Shield={int(enable_shield)} | "
        f"Warmup={warmup_episodes} | BC_end={bc_decay_end}"
    )

    train_fields = [
        "episode", "scenario", "num_nodes", "demand_scale", "stress", "is_warmup",
        "reward", "avg20", "kl", "entropy", "mean_delta", "ev", "clip_frac", "v_loss", "lr", "sec_per_ep",
    ]
    ctx = mp.get_context("spawn")
    ep_cursor = start_ep

    with ctx.Pool(processes=workers) as pool:
        val_scs = get_val_scenarios()
        expert_ref = {}
        if val_scs:
            sd0 = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            val_tasks_exp = [
                (n, nf, rf, VAL_STEPS, s, True, enable_shield, model_config, sd0)
                for (n, nf, rf) in val_scs
                for s in VAL_SEEDS
            ]
            by_sc = {}
            for n, r, _d in pool.map(_val_worker, val_tasks_exp):
                by_sc.setdefault(n, []).append(r)
            expert_ref = {n: float(np.mean(vals)) for n, vals in by_sc.items()}
            print("[VAL] expert reference rewards (3-seed mean):", {k: round(v, 2) for k, v in expert_ref.items()})
        next_val_ep = max(warmup_episodes + val_every, ((start_ep - 1) // val_every + 1) * val_every)

        while ep_cursor <= total_episodes:
            t0 = time.time()
            batch_eps = list(range(ep_cursor, min(ep_cursor + workers, total_episodes + 1)))
            state_dict_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}

            tasks = []
            for ep in batch_eps:
                is_warmup_phase = (ep <= warmup_episodes)
                sc_name, net_f, rou_f = random.choices(
                    scenarios, weights=[3.0 if s[0].startswith("train_osm_") else 1.0 for s in scenarios]
                )[0]
                stress = (random.random() < 0.45)
                d_scale = round(random.choice([
                    random.uniform(0.45, 0.80),
                    random.uniform(0.85, 1.25),
                    random.uniform(1.30, 1.75),
                ]), 2)
                ep_seed = seed + ep * 23
                tasks.append((
                    ep, sc_name, net_f, rou_f, episode_steps,
                    stress, d_scale, ep_seed, is_warmup_phase, enable_shield, model_config, state_dict_cpu
                ))

            trajectories = pool.map(_rollout_worker, tasks)

            prepared = []
            all_ret_flat, all_val_flat = [], []
            for tr in trajectories:
                adv, ret = compute_node_gae(
                    tr["buf_rewards"], tr["buf_values"], tr["buf_dones"], tr["next_val"]
                )
                all_ret_flat.append(ret.reshape(-1))
                all_val_flat.append(torch.stack(tr["buf_values"]).reshape(-1))
                adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
                dev_tr = {
                    "is_warmup": tr["is_warmup"],
                    "edge_index": tr["edge_index"].to(device),
                    "edge_attr": tr["edge_attr"].to(device),
                    "buf_obs_x": [t.to(device) for t in tr["buf_obs_x"]],
                    "buf_masks": [t.to(device) for t in tr["buf_masks"]],
                    "buf_hiddens": [t.to(device) for t in tr["buf_hiddens"]],
                    "buf_actions": [t.to(device) for t in tr["buf_actions"]],
                    "buf_expert": [t.to(device) for t in tr["buf_expert"]],
                    "buf_logprobs": [t.to(device) for t in tr["buf_logprobs"]],
                    "buf_next_q": [t.to(device) for t in tr["buf_next_q"]],
                }
                prepared.append((dev_tr, adv_n.to(device), ret.to(device)))

            cat_ret = torch.cat(all_ret_flat)
            cat_val = torch.cat(all_val_flat)
            var_y = torch.var(cat_ret)
            batch_ev = float(1.0 - torch.var(cat_ret - cat_val) / (var_y + 1e-8)) if var_y.item() > 1e-8 else 0.0
            ret_std = (cat_ret.std() + 1e-8).clamp_min(1.0).to(device)

            chunks = []
            for t_i, (dev_tr, _, _) in enumerate(prepared):
                T_len = len(dev_tr["buf_obs_x"])
                for start_i in range(0, T_len, chunk_len):
                    chunks.append((t_i, start_i, min(start_i + chunk_len, T_len)))

            all_warmup = all(tr["is_warmup"] for tr in trajectories)
            for p in model.phase_scorer.parameters():
                p.requires_grad = not all_warmup

            mid_ep = batch_eps[-1]
            if (not use_prior) or mid_ep <= warmup_episodes or mid_ep >= bc_decay_end:
                curr_bc_reg = 0.0
            else:
                frac = 1.0 - (mid_ep - warmup_episodes) / float(max(1, bc_decay_end - warmup_episodes))
                curr_bc_reg = bc_reg_init * frac

            model.train()
            kl_exceeded = False
            batch_kls, batch_ents, batch_deltas, batch_clips, batch_vlosses = [], [], [], [], []

            for _ in range(ppo_epochs):
                if kl_exceeded:
                    break
                random.shuffle(chunks)
                for mb_start in range(0, len(chunks), chunks_per_mb):
                    mb_chunks = chunks[mb_start:mb_start + chunks_per_mb]
                    losses = []
                    kls = []

                    for t_i, start_i, end_i in mb_chunks:
                        dev_tr, adv, ret = prepared[t_i]
                        e_idx = dev_tr["edge_index"]
                        e_attr = dev_tr["edge_attr"]
                        hid = dev_tr["buf_hiddens"][start_i].detach()

                        for idx in range(start_i, end_i):
                            norm_adv = adv[idx]
                            norm_ret = ret[idx] / ret_std
                            obs_x = dev_tr["buf_obs_x"][idx]
                            mask = dev_tr["buf_masks"][idx]
                            exp_act = dev_tr["buf_expert"][idx]
                            nxt_q = dev_tr["buf_next_q"][idx]

                            logits, new_val, f_pred, hid, neural_delta = model.forward(
                                obs_x, e_idx, e_attr, mask, hid, return_delta=True
                            )
                            v_loss = 0.5 * F.mse_loss(new_val / ret_std, norm_ret)
                            batch_vlosses.append(v_loss.item())
                            a_loss = F.mse_loss(f_pred, nxt_q)

                            if dev_tr["is_warmup"]:
                                step_loss = vf_coef * v_loss + aux_coef * a_loss
                            else:
                                dec_mask = (mask.sum(dim=-1) > 1).float()
                                dec_count = dec_mask.sum()

                                if dec_count.item() > 0:
                                    act = dev_tr["buf_actions"][idx]
                                    old_lp = dev_tr["buf_logprobs"][idx]
                                    dist = torch.distributions.Categorical(logits=logits)
                                    new_logp = dist.log_prob(act)
                                    node_entropy = dist.entropy()

                                    log_ratio = new_logp - old_lp
                                    ratio = torch.exp(log_ratio)
                                    with torch.no_grad():
                                        approx_kl = (((ratio - 1.0) - log_ratio) * dec_mask).sum() / dec_count
                                        kls.append(approx_kl)
                                        batch_kls.append(approx_kl.item())
                                        batch_ents.append(((node_entropy * dec_mask).sum() / dec_count).item())
                                        clip_f = (((ratio - 1.0).abs() > clip_coef).float() * dec_mask).sum() / dec_count
                                        batch_clips.append(clip_f.item())

                                    surr1 = ratio * norm_adv
                                    surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * norm_adv
                                    p_loss = -(torch.min(surr1, surr2) * dec_mask).sum() / dec_count
                                    ent_mean = (node_entropy * dec_mask).sum() / dec_count

                                    valid_phase_mask = mask.float() * dec_mask.unsqueeze(-1)
                                    vp_denom = valid_phase_mask.sum().clamp_min(1.0)
                                    reg_loss = (
                                        eff_delta_l2 * ((neural_delta ** 2) * valid_phase_mask).sum() / vp_denom
                                        if eff_delta_l2 > 0.0
                                        else 0.0
                                    )
                                    with torch.no_grad():
                                        batch_deltas.append(
                                            (neural_delta.abs() * valid_phase_mask).sum().item() / vp_denom.item()
                                        )

                                    if curr_bc_reg > 0.0:
                                        ce_per_node = F.cross_entropy(logits, exp_act, reduction="none")
                                        bc_reg = curr_bc_reg * (ce_per_node * dec_mask).sum() / dec_count
                                    else:
                                        bc_reg = 0.0

                                    step_loss = (
                                        p_loss + bc_reg + reg_loss
                                        + vf_coef * v_loss + aux_coef * a_loss - ent_coef * ent_mean
                                    )
                                else:
                                    step_loss = vf_coef * v_loss + aux_coef * a_loss

                            losses.append(step_loss)

                    optimizer.zero_grad()
                    torch.stack(losses).mean().backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    if kls and torch.stack(kls).mean().item() > target_kl:
                        kl_exceeded = True
                        break

            for p in model.phase_scorer.parameters():
                p.requires_grad = True

            for _ in trajectories:
                scheduler.step()

            batch_dt = time.time() - t0
            per_ep_dt = batch_dt / len(trajectories)
            mean_kl = float(np.mean(batch_kls)) if batch_kls else 0.0
            mean_ent = float(np.mean(batch_ents)) if batch_ents else 0.0
            mean_dlt = float(np.mean(batch_deltas)) if batch_deltas else 0.0
            mean_clip = float(np.mean(batch_clips)) if batch_clips else 0.0
            mean_vloss = float(np.mean(batch_vlosses)) if batch_vlosses else 0.0
            curr_lr = float(optimizer.param_groups[0]["lr"])

            for tr in trajectories:
                ep = tr["ep"]
                mode_tag = "CRIT-WM" if tr["is_warmup"] else "PPO-RL "
                reward_history.append(tr["ep_reward"])
                moving_avg = float(np.mean(reward_history[-20:]))

                ckpt = {
                    "version": "kairos_v56",
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "hidden_dim": model.hidden_dim,
                    "episode": ep,
                    "moving_reward": moving_avg,
                    "best_val": best_val,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "physics_scale": float(model.physics_scale.item()),
                }
                torch.save(ckpt, save_path)

                if ep % 25 == 0:
                    torch.save(ckpt, _derive_path(save_path, f"_ep{ep}"))

                _append_csv(train_csv, train_fields, {
                    "episode": ep,
                    "scenario": tr["sc_name"],
                    "num_nodes": tr["num_nodes"],
                    "demand_scale": tr["d_scale"],
                    "stress": int(tr["stress"]),
                    "is_warmup": int(tr["is_warmup"]),
                    "reward": round(tr["ep_reward"], 4),
                    "avg20": round(moving_avg, 4),
                    "kl": round(mean_kl, 6),
                    "entropy": round(mean_ent, 5),
                    "mean_delta": round(mean_dlt, 5),
                    "ev": round(batch_ev, 4),
                    "clip_frac": round(mean_clip, 4),
                    "v_loss": round(mean_vloss, 5),
                    "lr": round(curr_lr, 8),
                    "sec_per_ep": round(per_ep_dt, 2),
                })

                print(
                    f"[{mode_tag}] Ep {ep:03d}/{total_episodes:03d} | {tr['sc_name']:28s} "
                    f"(N={tr['num_nodes']:2d}, scale={tr['d_scale']:.2f}, stress={int(tr['stress'])}) | "
                    f"Rew: {tr['ep_reward']:8.2f} | Avg20: {moving_avg:8.2f} | "
                    f"KL:{mean_kl:.4f} Ent:{mean_ent:.3f} |d|:{mean_dlt:.3f} EV:{batch_ev:+.2f} Clip:{mean_clip:.2f} | {per_ep_dt:4.1f}s/ep",
                    flush=True,
                )

            ep_cursor += len(batch_eps)

            last_ep = ep_cursor - 1
            if val_scs and last_ep > warmup_episodes and last_ep >= next_val_ep:
                sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                val_tasks = [
                    (n, nf, rf, VAL_STEPS, s, False, enable_shield, model_config, sd)
                    for (n, nf, rf) in val_scs
                    for s in VAL_SEEDS
                ]
                by_sc = {}
                dis_sc = {}
                for n, r, d in pool.map(_val_worker, val_tasks):
                    by_sc.setdefault(n, []).append(r)
                    dis_sc.setdefault(n, []).append(d)
                rel = {
                    n: (float(np.mean(vals)) - expert_ref[n]) / (abs(expert_ref[n]) + 1e-9)
                    for n, vals in by_sc.items()
                }
                score = float(np.mean(list(rel.values())))
                is_best = score > best_val
                tag = ""
                if is_best:
                    best_val = score
                    torch.save({
                        "version": "kairos_v56",
                        "model_config": model_config,
                        "model_state_dict": model.state_dict(),
                        "hidden_dim": model.hidden_dim,
                        "episode": last_ep,
                        "best_val": best_val,
                        "physics_scale": float(model.physics_scale.item()),
                    }, best_path)
                    tag = "  <-- new best"

                val_row = {"episode": last_ep, "mean_vs_expert": round(score, 6), "is_best": int(is_best)}
                for n in sorted(rel.keys()):
                    val_row[f"{n}_rel"] = round(rel[n], 6)
                    val_row[f"{n}_diff"] = round(float(np.mean(dis_sc[n])), 4)
                _append_csv(val_csv, list(val_row.keys()), val_row)

                print(
                    f"[VAL] ep {last_ep:03d} | vs expert: {score:+.2%} | "
                    + " ".join(f"{n}={v:+.2%}" for n, v in rel.items())
                    + " | differs-from-expert: " + " ".join(f"{n}={np.mean(v):.0%}" for n, v in dis_sc.items())
                    + tag,
                    flush=True,
                )
                next_val_ep += val_every


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seq-len", type=int, default=8, help="Recurrent BPTT chunk length")
    parser.add_argument("--save", type=str, default="models/kairos_v56.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-every", type=int, default=12)
    parser.add_argument("--no-gnn", action="store_true", help="Ablation: replace GATv2 with local MLP")
    parser.add_argument("--no-gru", action="store_true", help="Ablation: replace GRU with feedforward layer")
    parser.add_argument("--no-prior", action="store_true", help="Ablation: vanilla PPO without physics prior")
    parser.add_argument("--no-shield", action="store_true", help="Ablation: disable neuro-symbolic safety shield")
    args = parser.parse_args()
    train(
        total_episodes=args.episodes,
        episode_steps=args.steps,
        num_workers=args.workers,
        lr=args.lr,
        seq_len=args.seq_len,
        save_path=args.save,
        resume=args.resume,
        seed=args.seed,
        val_every=args.val_every,
        use_gnn=not args.no_gnn,
        use_gru=not args.no_gru,
        use_prior=not args.no_prior,
        enable_shield=not args.no_shield,
    )