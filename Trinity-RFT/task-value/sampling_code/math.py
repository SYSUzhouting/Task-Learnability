import json
import os
import math
import argparse

def sample_dataset(input_dir, output_dir, num_samples):
    # 1. Parse paths and extract the new dataset name from the output directory
    new_dataset_name = os.path.basename(os.path.normpath(output_dir))
    
    input_jsonl = os.path.join(input_dir, "train", "train.jsonl")
    input_info = os.path.join(input_dir, "dataset_info.json")
    
    output_train_dir = os.path.join(output_dir, "train")
    output_jsonl = os.path.join(output_train_dir, "train.jsonl")
    output_info = os.path.join(output_dir, "dataset_info.json")

    # 2. Verify input path existence
    if not os.path.exists(input_jsonl):
        print(f"Error: Input data file not found at {input_jsonl}")
        return

    # 3. Create output directory structure
    os.makedirs(output_train_dir, exist_ok=True)

    # 4. Sampling logic
    print(f"  Sampling from {input_jsonl}...")
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_count = len(lines)
    if num_samples >= total_count:
        sampled_lines = lines
    else:
        # Uniform sampling index calculation
        indices = [math.floor(i * total_count / num_samples) for i in range(num_samples)]
        sampled_lines = [lines[i] for i in indices]

    # 5. Write sampled lines and compute total bytes
    new_bytes = 0
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for line in sampled_lines:
            f.write(line)
            new_bytes += len(line.encode('utf-8'))

    # 6. Parse and update dataset_info.json
    if os.path.exists(input_info):
        with open(input_info, 'r', encoding='utf-8') as f:
            info_data = json.load(f)
        
        # Update dataset name metadata
        info_data["dataset_name"] = new_dataset_name
        
        # Update dataset split statistics
        if "splits" in info_data and "train" in info_data["splits"]:
            info_data["splits"]["train"]["num_examples"] = len(sampled_lines)
            info_data["splits"]["train"]["num_bytes"] = new_bytes
        
        with open(output_info, 'w', encoding='utf-8') as f:
            json.dump(info_data, f, indent=2, ensure_ascii=False)
        print(f"  Successfully updated dataset_name to: '{new_dataset_name}'")
    else:
        print(f"  Warning: Original dataset_info.json not found.")

    print(f"\n=== Task Completed ===")
    print(f"  New directory: {output_dir}")
    print(f"  Sample count: {len(sampled_lines)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset sampling and configuration synchronization tool.")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to the original dataset directory containing train metadata")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Path to the designated output directory")
    parser.add_argument("--num", type=int, default=512, 
                        help="Target number of samples to extract (default: 512)")

    args = parser.parse_args()
    sample_dataset(args.input_dir, args.output_dir, args.num)