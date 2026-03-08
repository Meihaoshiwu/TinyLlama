import os
import json
from datasets import load_dataset

def download_c4_subset_raw() -> None:
    base_dir = os.environ.get("MuonEnvPath")
    if not base_dir:
        raise ValueError("环境变量 'MuonEnvPath' 未设置。")
    save_dir = os.path.join(base_dir, "Datasets")
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, output_filename)

    print(f"目标保存路径：{output_path}")
    dataset = load_dataset("allenai/c4", "en", split="train")

if __name__ == "__main__":
    download_c4_subset_raw()