from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Independent

from gb_agent.config import AgentConfig


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x, inplace=False)
        out = F.relu(self.conv1(out), inplace=True)
        out = self.conv2(out)
        return x + out


class ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res1 = ResidualBlock(out_ch)
        self.res2 = ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv(x))
        x = self.res1(x)
        x = self.res2(x)
        return x


class GBAActorCritic(nn.Module):
    """IMPALA ResNet + GRU multi-binary actor-critic for GBA (80x120 RGB x 4 stack)."""

    def __init__(self, cfg: AgentConfig | None = None):
        super().__init__()
        self.cfg = cfg or AgentConfig()
        in_ch = 3 * self.cfg.frame_stack

        self.encoder = nn.Sequential(
            ImpalaStage(in_ch, 32),
            ImpalaStage(32, 64),
            ImpalaStage(64, 64),
            nn.ReLU(inplace=True),
        )
        # Compute flattened conv output size dynamically from config
        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, self.cfg.frame_h, self.cfg.frame_w)
            flat_dim = self.encoder(dummy).flatten(1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, self.cfg.hidden_dim),
            nn.LayerNorm(self.cfg.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = (
            nn.GRU(self.cfg.hidden_dim, self.cfg.hidden_dim, batch_first=True)
            if self.cfg.use_gru
            else None
        )
        self.actor = nn.Linear(self.cfg.hidden_dim, self.cfg.num_buttons)
        self.critic = nn.Linear(self.cfg.hidden_dim, 1)

        # Orthogonal init (small actor head for stable RL & BC start)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.cfg.hidden_dim, device=device)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (..., C, H, W) uint8 or float in [0, 255] or [0, 1]
        if obs.dtype == torch.uint8:
            x = obs.float() / 255.0
        else:
            x = obs
        lead = x.shape[:-3]
        x = x.reshape(-1, *x.shape[-3:])
        h = self.encoder(x).flatten(1)
        h = self.fc(h)
        return h.reshape(*lead, self.cfg.hidden_dim)

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Supports single-step (B, C, H, W) or sequence (B, T, C, H, W).
        Returns (logits, value, next_hidden).
        """
        is_seq = obs.ndim == 5
        if not is_seq:
            obs = obs.unsqueeze(1)
            if done is not None:
                done = done.unsqueeze(1)

        B, T = obs.shape[:2]
        feat = self.encode(obs)  # (B, T, D)

        if self.gru is not None:
            if hidden is None:
                hidden = self.init_hidden(B, obs.device)
            if done is None:
                out, next_hidden = self.gru(feat, hidden)
            else:
                # Reset hidden state on episode boundaries inside a rollout chunk
                outputs = []
                h = hidden
                for t in range(T):
                    mask = (1.0 - done[:, t].float()).view(1, B, 1)
                    h = h * mask
                    o, h = self.gru(feat[:, t : t + 1], h)
                    outputs.append(o)
                out = torch.cat(outputs, dim=1)
                next_hidden = h
        else:
            out = feat
            next_hidden = hidden if hidden is not None else self.init_hidden(B, obs.device)

        logits = self.actor(out)
        value = self.critic(out).squeeze(-1)

        if not is_seq:
            logits = logits.squeeze(1)
            value = value.squeeze(1)
        return logits, value, next_hidden

    def dist(self, logits: torch.Tensor) -> Independent:
        return Independent(Bernoulli(logits=logits), 1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
        threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, next_hidden = self.forward(obs, hidden)
        dist = self.dist(logits)
        if deterministic:
            action = (torch.sigmoid(logits) > threshold).float()
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, next_hidden


def save_checkpoint(
    path: str | Path,
    model: GBAActorCritic,
    stage: str,
    step: int,
    extra: dict | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": asdict(model.cfg),
        "stage": stage,
        "step": step,
        "extra": extra or {},
    }
    torch.save(payload, p)
    return p


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[GBAActorCritic, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = AgentConfig(**ckpt["config"])
    model = GBAActorCritic(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt
