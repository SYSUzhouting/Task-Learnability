import json
import os
import math
import argparse

def sample_logic_dataset(input_dir, output_dir, num_samples):
    # 1. Extract the new dataset name from the output directory path
    new_dataset_name = os.path.basename(os.path.normpath(output_dir))
    
    # Define paths
    input_jsonl = os.path.join(input_dir, "train", "train.jsonl")
    input_infos = os.path.join(input_dir, "dataset_infos.json")
    
    output_train_dir = os.path.join(output_dir, "train")
    output_jsonl = os.path.join(output_train_dir, "train.jsonl")
    output_infos = os.path.join(output_dir, "dataset_infos.json")
    output_dict = os.path.join(output_dir, "dataset_dict.json")

    # 2. Check input path
    if not os.path.exists(input_jsonl):
        print(f"Error: Input data not found at {input_jsonl}")
        return

    # 3. Create output directory
    os.makedirs(output_train_dir, exist_ok=True)

    # 4. Uniform sampling from train.jsonl
    print(f"  Sampling uniformly from: {input_jsonl}")
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_count = len(lines)
    if num_samples >= total_count:
        sampled_lines = lines
    else:
        indices = [math.floor(i * total_count / num_samples) for i in range(num_samples)]
        sampled_lines = [lines[i] for i in indices]

    # Write sampled data and track byte size
    new_bytes = 0
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for line in sampled_lines:
            f.write(line)
            new_bytes += len(line.encode('utf-8'))

    # 5. Update metadata in dataset_infos.json (nested under default schema)
    if os.path.exists(input_infos):
        with open(input_infos, 'r', encoding='utf-8') as f:
            infos_data = json.load(f)
        
        if "default" in infos_data:
            train_info = infos_data["default"].get("splits", {}).get("train", {})
            if train_info:
                train_info["num_examples"] = len(sampled_lines)
                train_info["num_bytes"] = new_bytes
                train_info["dataset_name"] = new_dataset_name
        
        with open(output_infos, 'w', encoding='utf-8') as f:
            json.dump(infos_data, f, indent=2, ensure_ascii=False)
        print(f"  Updated dataset_infos.json (Dataset Name: {new_dataset_name})")

    # 6. Generate dataset_dict.json
    dict_content = {"splits": ["train"]}
    with open(output_dict, 'w', encoding='utf-8') as f:
        json.dump(dict_content, f)
    print(f"  Generated dataset_dict.json")

    print(f"\n=== Task Completed ===")
    print(f"  Export directory: {output_dir}")
    print(f"  Final sample count: {len(sampled_lines)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uniform sampling script designed for standard dataset structures.")
    parser.add_argument("--input_dir", type=str, required=True, 
                        help="Path to the original input directory containing train dataset")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Path to the target output directory")
    parser.add_argument("--num", type=int, default=512, 
                        help="Number of samples to extract (default: 512)")

    args = parser.parse_args()
    sample_logic_dataset(args.input_dir, args.output_dir, args.num)