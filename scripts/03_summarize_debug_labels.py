from __future__ import annotations

import argparse
import collections
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize weak macro labels in debug JSONL.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--examples_per_action", type=int, default=3)
    args = parser.parse_args()

    counts = collections.Counter()
    sources = collections.Counter()
    by_action_source = collections.Counter()
    examples = collections.defaultdict(list)

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            action = item["macro_action"]
            source = item["macro_action_source"]
            counts[action] += 1
            sources[source] += 1
            by_action_source[(action, source)] += 1
            if action != "None" and len(examples[action]) < args.examples_per_action:
                examples[action].append(item)

    print("Macro action distribution:")
    for action, count in counts.most_common():
        print(f"  {action:24s} {count}")

    print("\nSource distribution:")
    for source, count in sources.most_common():
        print(f"  {source:28s} {count}")

    print("\nAction/source distribution:")
    for (action, source), count in by_action_source.most_common():
        print(f"  {action:24s} {source:28s} {count}")

    print("\nExamples:")
    for action, items in examples.items():
        print(f"\n[{action}]")
        for item in items:
            deltas = {k: round(v, 4) for k, v in item["future_delta"].items()}
            print(
                f"  {item['sample_id']} conf={item['macro_action_confidence']} "
                f"source={item['macro_action_source']} low_action={item['low_action']} deltas={deltas}"
            )


if __name__ == "__main__":
    main()
