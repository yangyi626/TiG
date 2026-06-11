from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


ACTION_HEADS = [13, 25, 42, 42, 39]


class MacroBCH5Dataset(Dataset):
    def __init__(self, data_dir: str, max_samples: int = 0, only_labeled: bool = True, seed: int = 42) -> None:
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.hdf5"), key=lambda p: (len(p.name), p.name))
        if not self.files:
            raise FileNotFoundError(f"No hdf5 files under {data_dir}")

        rng = random.Random(seed)
        self.index: list[tuple[int, int]] = []
        self.lengths = []
        for file_idx, path in enumerate(self.files):
            with h5py.File(path, "r") as f:
                mask = f["macro_action_mask_s"][:]
                if only_labeled:
                    ts = sorted(set(int(t) for t in mask.nonzero()[0]))
                    self.index.extend((file_idx, t) for t in ts)
                else:
                    self.index.extend((file_idx, t) for t in range(mask.shape[0]))
                self.lengths.append(int(mask.shape[0]))

        rng.shuffle(self.index)
        if max_samples and len(self.index) > max_samples:
            self.index = self.index[:max_samples]
        self._handles: dict[int, h5py.File] = {}

    def __len__(self) -> int:
        return len(self.index)

    def _file(self, file_idx: int) -> h5py.File:
        if file_idx not in self._handles:
            self._handles[file_idx] = h5py.File(self.files[file_idx], "r")
        return self._handles[file_idx]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        file_idx, t = self.index[idx]
        f = self._file(file_idx)
        return {
            "obs": torch.tensor(f["observation_s"][t], dtype=torch.float32),
            "legal": torch.tensor(f["legal_action_s"][t], dtype=torch.float32),
            "action": torch.tensor(f["action_s"][t], dtype=torch.long),
            "sub_action": torch.tensor(f["sub_action_s"][t], dtype=torch.float32),
            "macro": torch.tensor(f["macro_action_s"][t], dtype=torch.long),
            "macro_mask": torch.tensor(f["macro_action_mask_s"][t], dtype=torch.float32),
        }


class MacroBCController(nn.Module):
    def __init__(self, obs_dim: int = 4586, num_macro_actions: int = 11, macro_dim: int = 32, hidden_dim: int = 512) -> None:
        super().__init__()
        self.macro_emb = nn.Embedding(num_macro_actions, macro_dim)
        self.encoder = nn.Sequential(
            nn.LayerNorm(obs_dim + macro_dim),
            nn.Linear(obs_dim + macro_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, n) for n in ACTION_HEADS])

    def forward(self, obs: torch.Tensor, macro: torch.Tensor) -> list[torch.Tensor]:
        macro_emb = self.macro_emb(macro)
        x = torch.cat([obs, macro_emb], dim=-1)
        h = self.encoder(x)
        return [head(h) for head in self.heads]


def masked_bc_loss(logits_list: list[torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
    legal_splits = torch.split(batch["legal"], ACTION_HEADS, dim=-1)
    action = batch["action"]
    sub_action = batch["sub_action"]
    macro_mask = batch["macro_mask"].unsqueeze(-1)

    total_loss = torch.zeros((), device=action.device)
    total_weight = torch.zeros((), device=action.device)
    correct_weight = torch.zeros((), device=action.device)
    for head_idx, logits in enumerate(logits_list):
        legal = legal_splits[head_idx]
        masked_logits = logits.masked_fill(legal <= 0, -1e9)
        target = action[..., head_idx]
        weight = sub_action[..., head_idx] * macro_mask.squeeze(-1)
        ce = F.cross_entropy(masked_logits.reshape(-1, masked_logits.shape[-1]), target.reshape(-1), reduction="none")
        ce = ce.reshape_as(weight)
        total_loss = total_loss + (ce * weight).sum()
        total_weight = total_weight + weight.sum()
        pred = masked_logits.argmax(dim=-1)
        correct_weight = correct_weight + ((pred == target).float() * weight).sum()

    loss = total_loss / total_weight.clamp_min(1.0)
    acc = correct_weight / total_weight.clamp_min(1.0)
    return loss, {"head_acc": float(acc.detach().cpu()), "active_heads": float(total_weight.detach().cpu())}


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, step: int, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "args": vars(args),
            "action_heads": ACTION_HEADS,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a macro-conditioned BC controller.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--macro_dim", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_steps", type=int, default=20)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MacroBCH5Dataset(args.data_dir, max_samples=args.max_samples, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    model = MacroBCController(hidden_dim=args.hidden_dim, macro_dim=args.macro_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "data_dir": args.data_dir,
        "num_samples": len(dataset),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "action_heads": ACTION_HEADS,
    }
    (output_dir / "train_config.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    step = 0
    model.train()
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"macro bc epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = model(batch["obs"], batch["macro"])
            loss, info = masked_bc_loss(logits, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            step += 1
            if step % args.log_steps == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}", head_acc=f"{info['head_acc']:.4f}", active=f"{info['active_heads']:.0f}")
            if args.save_steps and step % args.save_steps == 0:
                save_checkpoint(output_dir / f"checkpoint_{step}.pt", model, optimizer, step, args)

    save_checkpoint(output_dir / "model_final.pt", model, optimizer, step, args)


if __name__ == "__main__":
    main()
