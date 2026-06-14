import argparse
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict


# ─── Extract user text from prompt_text ──────────────────────────────────────

def extract_user_text_qwen(prompt: str) -> str:
    """Extract user text under Qwen format template."""
    match = re.search(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', prompt, re.DOTALL)
    return match.group(1).strip() if match else prompt.strip()


def extract_user_text_raw(prompt: str) -> str:
    """Return raw prompt text directly."""
    return prompt.strip()


EXTRACTORS = {
    'qwen': extract_user_text_qwen,
    'raw':  extract_user_text_raw,
}


# ─── Load pass rates from experience_buffer.jsonl ───────────────────────────

def load_pass_rates(jsonl_path: str, extractor) -> dict:
    """
    Parse experience_buffer.jsonl to aggregate accuracy by task.
    Returns: {task_text: avg_pass_rate}
    """
    task_acc   = defaultdict(list)   # task_text -> [accuracy, ...]
    task_text  = {}                  # task_index -> task_text

    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Experience buffer not found: {jsonl_path}")

    print(f"  Loading experience buffer from: {jsonl_path}")
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Warning: Failed to parse JSON at line {i+1}, skipping. Error: {e}")
                continue

            idx         = row['info']['task_index']['index']
            accuracy    = float(row['metrics']['accuracy'])
            prompt_text = row.get('prompt_text', '')
            user_text   = extractor(prompt_text)

            task_acc[user_text].append(accuracy)
            if idx not in task_text:
                task_text[idx] = user_text

    pass_rates = {text: float(np.mean(accs)) for text, accs in task_acc.items()}
    print(f"  Loaded pass rates for {len(pass_rates)} unique tasks.")
    return pass_rates


# ─── Load/Save Dataset ────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == '.parquet':
        df = pd.read_parquet(path)
    elif suffix == '.jsonl':
        with open(path, 'r', encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        df = pd.DataFrame(records)
    elif suffix == '.json':
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}. Supported formats: .parquet / .jsonl / .json")
    print(f"  Loaded dataset: {path} with {len(df)} records.")
    return df


def save_dataset(df: pd.DataFrame, path: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    if suffix == '.parquet':
        df.to_parquet(path, index=False)
    elif suffix == '.jsonl':
        records = df.to_dict(orient='records')
        with open(path, 'w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    elif suffix == '.json':
        df.to_json(path, orient='records', force_ascii=False, indent=2)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    print(f"  Saved output dataset to: {path}")


# ─── Main Logic ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract pass rates from experience buffer and append to dataset.")
    parser.add_argument('--experience_buffer', required=True,
                        help='Path to the experience_buffer.jsonl file')
    parser.add_argument('--dataset',           required=True,
                        help='Path to the original dataset (.parquet / .jsonl / .json)')
    parser.add_argument('--key',               required=True,
                        help='New field name to be added (e.g., pre_pass_rate)')
    parser.add_argument('--output',            required=True,
                        help='Path to save the output dataset')
    parser.add_argument('--match_field',       default='problem',
                        help='The column name in dataset used to match task text (default: problem)')
    parser.add_argument('--prompt_template',   default='qwen',
                        choices=['qwen', 'raw'],
                        help='Template style to extract user text from prompt_text (default: qwen)')
    parser.add_argument('--default_value',     default=0, type=float,
                        help='Default value filled for unmatched tasks (default: 0)')
    args = parser.parse_args()

    extractor = EXTRACTORS[args.prompt_template]

    print("\n=== Step 1: Loading pass rates from experience buffer ===")
    pass_rates = load_pass_rates(args.experience_buffer, extractor)

    print("\n=== Step 2: Loading original dataset ===")
    df = load_dataset(args.dataset)

    if args.match_field not in df.columns:
        raise ValueError(
            f"Match field '{args.match_field}' not found in dataset. "
            f"Available columns: {list(df.columns)}"
        )
 
    if args.key in df.columns:
        raise ValueError(
            f"Target key '{args.key}' already exists in dataset. "
            f"Please specify a different name or remove the existing column."
        )

    print(f"\n=== Step 3: Matching tasks and writing field '{args.key}' ===")

    df['_match_text'] = df[args.match_field].apply(
        lambda x: extractor(str(x)) if pd.notna(x) else ''
    )

    df[args.key] = df['_match_text'].map(pass_rates)

    matched   = df[args.key].notna().sum()
    unmatched = df[args.key].isna().sum()
    print(f"  Successfully matched: {matched} / {len(df)}")
    print(f"  Unmatched:   {unmatched} / {len(df)}")

    if unmatched > 0:
        default = args.default_value if args.default_value is not None else float('nan')
        df[args.key] = df[args.key].fillna(default)
        print(f"  Filling default value for unmatched tasks: {default}")

    df = df.drop(columns=['_match_text'])

    print(f"\n=== Step 4: Saving output ===")
    save_dataset(df, args.output)

    print(f"\nCompleted. Field '{args.key}' has been integrated successfully.")
    print(f"  Pass rate statistics:")
    col = df[args.key]
    print(f"    min={col.min():.4f}, max={col.max():.4f}, "
          f"mean={col.mean():.4f}, nan={col.isna().sum()}")


if __name__ == '__main__':
    main()