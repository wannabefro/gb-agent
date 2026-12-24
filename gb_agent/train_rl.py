"""Multi-game Recurrent PPO trainer with BC warm-start + KL-to-BC anchor."""

import argparse
import copy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from gb_agent.config import AgentConfig
from gb_agent.env import make_multi_game_vec_env
from gb_agent.model import GBAActorCritic, load_checkpoint, save_checkpoint


def train_rl(
    rom_dir: str | Path,
    state_dir: str | Path | None = None,
    out_dir: str | Path = "checkpoints",
    init_bc: str | Path | None = None,
    resume_ckpt: str | Path | None = None,
    num_envs: int = 8,
    rollout_steps: int = 128,
    total_updates: int = 200,
    ppo_epochs: int = 4,
    minibatch_envs: int = 4,
    lr: float = 2.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    kl_coef: float = 0.05,
    value_warmup_updates: int = 5,
    save_every: int = 25,
    max_ep_steps: int = 1800,
    on_update=None,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device.type == "cuda"

    global_steps = 0
    if resume_ckpt and Path(resume_ckpt).exists():
        model, ckpt = load_checkpoint(resume_ckpt, device=device)
        cfg = model.cfg
        global_steps = int(ckpt.get("step", 0))
        bc_anchor = None
        if init_bc and Path(init_bc).exists():
            bc_anchor, _ = load_checkpoint(init_bc, device=device)
            bc_anchor.eval()
            for p in bc_anchor.parameters():
                p.requires_grad_(False)
        value_warmup_updates = 0
        print(f"Resumed PPO from {resume_ckpt} (step={global_steps})")
    elif init_bc and Path(init_bc).exists():
        model, ckpt = load_checkpoint(init_bc, device=device)
        cfg = model.cfg
        bc_anchor = copy.deepcopy(model).eval()
        for p in bc_anchor.parameters():
            p.requires_grad_(False)
        print(f"Warm-started PPO from BC checkpoint: {init_bc} (stage={ckpt.get('stage')})")
    else:
        cfg = AgentConfig()
        model = GBAActorCritic(cfg).to(device)
        bc_anchor = None
        value_warmup_updates = 0
        print("Starting PPO from scratch (pure RL)")

    envs = make_multi_game_vec_env(rom_dir, state_dir, num_envs=num_envs, cfg=cfg, max_steps=max_ep_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5)

    obs_np, _ = envs.reset()
    next_obs = torch.from_numpy(obs_np).to(device)
    next_done = torch.zeros(num_envs, device=device)
    next_hidden = model.init_hidden(num_envs, device)

    # Preallocate rollout buffers: (T, N, ...)
    T, N = rollout_steps, num_envs
    obs_buf = torch.zeros((T, N, 3 * cfg.frame_stack, cfg.frame_h, cfg.frame_w), dtype=torch.uint8, device=device)
    act_buf = torch.zeros((T, N, cfg.num_buttons), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, N), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, N), dtype=torch.float32, device=device)

    t0 = time.time()
    print(f"RL training on {device} | envs={N} | rollout={T} | updates={total_updates}")

    try:
        for update in range(1, total_updates + 1):
            init_hidden = next_hidden.detach().clone()
            model.eval()
            for t in range(T):
                obs_buf[t] = next_obs
                done_buf[t] = next_done
                with torch.no_grad():
                    # Reset hidden for envs that finished on the previous step
                    h_in = next_hidden * (1.0 - next_done).view(1, N, 1)
                    action, logp, val, next_hidden = model.act(next_obs, h_in)
                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = val

                obs_np, rew, term, trunc, _ = envs.step(action.cpu().numpy().astype(np.uint8))
                done = np.logical_or(term, trunc)
                rew_buf[t] = torch.from_numpy(rew.astype(np.float32)).to(device)
                next_obs = torch.from_numpy(obs_np).to(device)
                next_done = torch.from_numpy(done.astype(np.float32)).to(device)
                global_steps += N

            # Bootstrap GAE advantages
            with torch.no_grad():
                h_boot = next_hidden * (1.0 - next_done).view(1, N, 1)
                _, next_val, _ = model(next_obs, h_boot)
                adv = torch.zeros_like(rew_buf)
                last_gae = 0.0
                for t in reversed(range(T)):
                    if t == T - 1:
                        nonterm = 1.0 - next_done
                        next_v = next_val
                    else:
                        nonterm = 1.0 - done_buf[t + 1]
                        next_v = val_buf[t + 1]
                    delta = rew_buf[t] + gamma * next_v * nonterm - val_buf[t]
                    last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                    adv[t] = last_gae
                returns = adv + val_buf

            # PPO update over env minibatches (preserving temporal order for GRU)
            model.train()
            warmup = update <= value_warmup_updates
            cur_kl_coef = kl_coef * max(0.0, 1.0 - update / max(1, total_updates)) if bc_anchor else 0.0

            # Transpose to (N, T, ...) for batch_first GRU
            b_obs = obs_buf.transpose(0, 1)
            b_act = act_buf.transpose(0, 1)
            b_logp = logp_buf.transpose(0, 1)
            b_adv = adv.transpose(0, 1)
            b_ret = returns.transpose(0, 1)
            b_done = done_buf.transpose(0, 1)

            env_perm = torch.arange(N, device=device)
            mb_size = min(minibatch_envs, N)
            last_pg, last_vf, last_ent = 0.0, 0.0, 0.0

            for _ in range(ppo_epochs):
                perm = env_perm[torch.randperm(N, device=device)]
                for start in range(0, N, mb_size):
                    idx = perm[start : start + mb_size]
                    mb_adv = b_adv[idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        logits, new_val, _ = model(b_obs[idx], init_hidden[:, idx], b_done[idx])
                        dist = model.dist(logits)
                        new_logp = dist.log_prob(b_act[idx])
                        ent = dist.entropy().mean()

                        vf_loss = 0.5 * F.mse_loss(new_val, b_ret[idx])
                        if warmup:
                            loss = vf_loss
                            pg_loss = torch.tensor(0.0, device=device)
                        else:
                            ratio = (new_logp - b_logp[idx]).exp()
                            pg1 = -mb_adv * ratio
                            pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                            pg_loss = torch.max(pg1, pg2).mean()
                            loss = pg_loss + vf_coef * vf_loss - ent_coef * ent

                            if bc_anchor is not None and cur_kl_coef > 0:
                                with torch.no_grad():
                                    bc_logits, _, _ = bc_anchor(b_obs[idx], init_hidden[:, idx], b_done[idx])
                                p_cur = torch.sigmoid(logits)
                                p_bc = torch.sigmoid(bc_logits)
                                kl = (
                                    p_cur * (torch.log(p_cur + 1e-6) - torch.log(p_bc + 1e-6))
                                    + (1 - p_cur) * (torch.log(1 - p_cur + 1e-6) - torch.log(1 - p_bc + 1e-6))
                                ).sum(dim=-1).mean()
                                loss = loss + cur_kl_coef * kl

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    last_pg, last_vf, last_ent = pg_loss.item(), vf_loss.item(), ent.item()

            if update == 1 or update % 10 == 0 or update == total_updates:
                sps = global_steps / max(1e-3, time.time() - t0)
                mean_rew = rew_buf.sum(dim=0).mean().item()
                print(
                    f"Upd {update:4d}/{total_updates} | steps={global_steps:7d} | sps={sps:6.0f} | "
                    f"rollout_rew={mean_rew:.3f} | pg={last_pg:.4f} | vf={last_vf:.4f} | ent={last_ent:.3f}"
                )

            if on_update is not None:
                on_update({
                    "update": update, "total_updates": total_updates, "step": global_steps,
                    "sps": global_steps / max(1e-3, time.time() - t0),
                    "mean_rew": rew_buf.sum(dim=0).mean().item(),
                    "pg_loss": last_pg, "vf_loss": last_vf, "entropy": last_ent,
                    "obs": obs_buf[-1].cpu().numpy(), "actions": act_buf[-1].cpu().numpy(),
                })

            if update % save_every == 0 or update == total_updates:
                save_checkpoint(Path(out_dir) / "rl_latest.pt", model, stage="rl", step=global_steps)
    finally:
        envs.close()

    final_path = Path(out_dir) / "rl_latest.pt"
    print(f"Saved RL checkpoint -> {final_path}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-game GBA PPO trainer (supports BC warm-start)")
    parser.add_argument("--rom-dir", default="roms")
    parser.add_argument("--state-dir", default="states")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--init-bc", default=None)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--total-updates", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--value-warmup", type=int, default=5)
    args = parser.parse_args()
    train_rl(
        rom_dir=args.rom_dir,
        state_dir=args.state_dir,
        out_dir=args.out_dir,
        init_bc=args.init_bc,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.total_updates,
        lr=args.lr,
        kl_coef=args.kl_coef,
        value_warmup_updates=args.value_warmup,
    )


if __name__ == "__main__":
    main()
