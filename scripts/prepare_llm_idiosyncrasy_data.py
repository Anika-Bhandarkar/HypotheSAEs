"""Reshape individual Claude and ChatGPT conversation data into a schema that matches demo_data's.

Input: file paths to two JSON files, each a list of conversations, where a conversation is a list of
{"role": ..., "content": ...} messages (a user prompt followed by an assistant response). Expected schema should match the data at https://github.com/locuslab/llm-idiosyncrasies, and responses should appear in the same order for both LLMs. 

Output: JSONL files matching the schema in the demo_data directory.
    prompt_id, model, label (1 = Claude, 0 = ChatGPT), text (assistant response), prompt

There are a total of 11,000 prompts, meaning 22,000 total data points, which are split into train/val/holdout sizes of 18K/2K/2K by prompt to mimic the sizes in the repo. 
"""

import argparse
import json
import random
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS = {"claude": 1, "chatgpt": 0}


def load_conversations(path: Path, model: str) -> list[tuple[str, str]]:
    """Return a (prompt, response) pair per conversation."""
    with open(path, encoding="utf-8") as f:
        conversations = json.load(f)
    if not isinstance(conversations, list):
        raise ValueError(f"{path}: expected a JSON list of conversations, got {type(conversations).__name__}")

    pairs = []
    for i, conv in enumerate(conversations):
        if not isinstance(conv, list):
            raise ValueError(f"{path}: conversation {i} is not a list of messages")
        user = [m["content"] for m in conv if m.get("role") == "user"]
        assistant = [m["content"] for m in conv if m.get("role") == "assistant"]
        if len(user) != 1 or len(assistant) != 1:
            raise ValueError(
                f"{path}: conversation {i} has {len(user)} user and {len(assistant)} assistant messages; "
                "expected exactly one of each"
            )
        if not assistant[0].strip():
            raise ValueError(f"{path}: conversation {i} has an empty {model} response")
        pairs.append((user[0], assistant[0]))
    return pairs


def write_jsonl(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def size_tag(n: int) -> str:
    return f"{n // 1000}K" if n % 1000 == 0 else str(n)


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claude", type=Path, required=True, help="Path to the Claude conversations JSON")
    parser.add_argument("--chatgpt", type=Path, required=True, help="Path to the ChatGPT conversations JSON")
    parser.add_argument("--out_dir", type=Path, default=REPO_ROOT / "llm_idiosyncrasy_data")
    parser.add_argument("--n_val_prompts", type=int, default=1000, help="Prompts in val (2 rows each)")
    parser.add_argument("--n_holdout_prompts", type=int, default=1000, help="Prompts in holdout (2 rows each)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def prepare(
    args: argparse.Namespace,
    file_prefix: str = "llm-idiosyncrasy",
    transform: Optional[Callable[[str], str]] = None,
) -> None:
    """Load, pair, split by prompt, and write JSONL files named {file_prefix}-{split}-{size}.json.

    transform, if given, is applied to every response text. The split depends only on the seed and
    the number of prompts, so runs with different transforms share the same prompts per split.
    """
    claude = load_conversations(args.claude.expanduser(), "claude")
    chatgpt = load_conversations(args.chatgpt.expanduser(), "chatgpt")

    # Pair by position, and check the prompts really match.
    if len(claude) != len(chatgpt):
        raise ValueError(f"Files have different numbers of conversations: {len(claude)} vs {len(chatgpt)}")
    mismatched = [i for i, (c, g) in enumerate(zip(claude, chatgpt)) if c[0] != g[0]]
    if mismatched:
        raise ValueError(f"{len(mismatched)} conversations have different prompts across files (first: index {mismatched[0]})")

    n_prompts = len(claude)
    n_train_prompts = n_prompts - args.n_val_prompts - args.n_holdout_prompts
    if n_train_prompts <= 0:
        raise ValueError(f"Only {n_prompts} prompts; not enough for the requested val/holdout sizes")

    # Split prompt ids so both responses to a prompt stay in the same split.
    rng = random.Random(args.seed)
    prompt_ids = list(range(n_prompts))
    rng.shuffle(prompt_ids)
    split_ids = {
        "holdout": prompt_ids[: args.n_holdout_prompts],
        "val": prompt_ids[args.n_holdout_prompts : args.n_holdout_prompts + args.n_val_prompts],
        "train": prompt_ids[args.n_holdout_prompts + args.n_val_prompts :],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, ids in split_ids.items():
        rows = []
        for pid in ids:
            for model, pairs in (("claude", claude), ("chatgpt", chatgpt)):
                prompt, response = pairs[pid]
                text = transform(response) if transform else response
                if not text.strip():
                    raise ValueError(f"{model} response for prompt {pid} is empty after the transform")
                rows.append(
                    {"prompt_id": pid, "model": model, "label": LABELS[model], "text": text, "prompt": prompt}
                )
        rng.shuffle(rows)
        out_path = args.out_dir / f"{file_prefix}-{split}-{size_tag(len(rows))}.json"
        write_jsonl(rows, out_path)
        n_claude = sum(r["label"] for r in rows)
        print(f"{split:8s} {len(ids):6d} prompts -> {len(rows):6d} rows ({n_claude} Claude / {len(rows) - n_claude} ChatGPT): {out_path}")


def main() -> None:
    prepare(build_arg_parser(__doc__).parse_args())


if __name__ == "__main__":
    main()
