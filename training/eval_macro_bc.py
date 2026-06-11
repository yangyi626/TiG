from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_macro_bc import MacroBCH5Dataset, MacroBCController, masked_bc_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a macro-conditioned BC controller.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    model = MacroBCController(
        hidden_dim=int(ckpt_args.get("hidden_dim", 512)),
        macro_dim=int(ckpt_args.get("macro_dim", 32)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    dataset = MacroBCH5Dataset(args.data_dir, max_samples=args.max_samples, seed=123)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    total_loss = 0.0
    total_batches = 0
    total_active = 0.0
    weighted_acc = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval macro bc"):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = model(batch["obs"], batch["macro"])
            loss, info = masked_bc_loss(logits, batch)
            active = info["active_heads"]
            total_loss += float(loss.cpu())
            total_batches += 1
            total_active += active
            weighted_acc += info["head_acc"] * active

    summary = {
        "checkpoint": args.checkpoint,
        "data_dir": args.data_dir,
        "num_samples": len(dataset),
        "active_heads": total_active,
        "mean_loss": total_loss / max(1, total_batches),
        "weighted_head_acc": weighted_acc / max(1.0, total_active),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
