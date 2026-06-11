from __future__ import annotations

import argparse
import json
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)


def load_rows(path: str, max_samples: int) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def get_prompt(row: dict, tokenizer) -> str:
    if "prompt" in row:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)


def extract_answer(text: str) -> str | None:
    m = ANSWER_RE.search(text)
    if not m:
        return None
    return m.group(1).split(",")[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TiG macro planner answer format/action accuracy.")
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = load_rows(args.eval_file, args.max_samples)
    correct = 0
    format_ok = 0
    examples = []
    for row in rows:
        prompt = get_prompt(row, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        pred = extract_answer(gen)
        gt = row["gt_action"]
        if pred is not None:
            format_ok += 1
        if pred == gt:
            correct += 1
        if len(examples) < 5:
            examples.append({"sample_id": row["sample_id"], "gt": gt, "pred": pred, "generation": gen[:500]})

    summary = {
        "num_samples": len(rows),
        "format_ok": format_ok,
        "format_rate": format_ok / max(1, len(rows)),
        "correct": correct,
        "accuracy": correct / max(1, len(rows)),
        "examples": examples,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
