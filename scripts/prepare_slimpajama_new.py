import json
import glob
import os
from pathlib import Path
import sys
from typing import List
import numpy as np
from tqdm import tqdm
from multiprocessing import Process, cpu_count

# support running without installing as a package
wd = Path(__file__).parent.parent.resolve()
sys.path.append(str(wd))

import lit_gpt.packed_dataset as packed_dataset
from lit_gpt import Tokenizer

# 修改1: 只处理chunk1的数据
slimpajama_sets = {
    "train": "train/chunk1/*.zst",
}


def prepare_full(
    source_path: Path,
    tokenizer_path: Path,
    destination_path: Path,
    chunk_size: int,
    split: str="train",
    filenames_subset: List[str] = None,
    process_id: int = 0
) -> None:
    import zstandard as zstd

    destination_path.mkdir(parents=True, exist_ok=True)
    print(f"[DEBUG] tokenizer_path: {tokenizer_path}, type: {type(tokenizer_path)}")
    print(f"[DEBUG] tokenizer_path exists: {tokenizer_path.exists()}")
    tokenizer = Tokenizer(tokenizer_path)

    # Use the provided filenames_subset or default to all filenames
    filenames = filenames_subset 
    
    if not filenames:
        raise RuntimeError(
            f"No files matching {slimpajama_sets[split]} found at {source_path}. \n"
            "Make sure you download the data..."
        )

    builder = packed_dataset.PackedDatasetBuilder(
        outdir=destination_path,
        prefix=f"{split}_slimpajama_{process_id}",  # Use process_id to differentiate builders
        chunk_size=chunk_size,
        sep_token=tokenizer.bos_id,
        dtype="auto",
        vocab_size=tokenizer.vocab_size,
    )

    # 修改2: 添加token计数变量和进度跟踪
    total_tokens_in_process = 0
    files_processed_in_process = 0
    
    for file_idx, filepath in enumerate(filenames):
        # 修改3: 每10个文件打印一次进度（针对子进程）
        if file_idx % 10 == 0:
            print(f"[Process {process_id}] 进度: 已处理 {file_idx}/{len(filenames)} 个文件")
        
        print(f"[Process {process_id}] Processing {filepath}")
        with zstd.open(open(filepath, "rb"), "rt", encoding="utf-8") as f:
            for row in tqdm(f, desc=f"Processing {os.path.basename(filepath)}"):
                text = json.loads(row)["text"]
                if json.loads(row)["meta"]["redpajama_set_name"] == "RedPajamaGithub":
                    continue # we don't want to include the github data
                text_ids = tokenizer.encode(text)
                builder.add_array(np.array(text_ids, dtype=builder.dtype))
                total_tokens_in_process += len(text_ids)
        
        files_processed_in_process += 1
    
    # 修改4: 进程结束时打印token统计
    print(f"[Process {process_id}] 完成: 处理了 {files_processed_in_process} 个文件，共 {total_tokens_in_process:,} 个tokens")
    
    # 返回token数量供主进程统计
    return total_tokens_in_process

    # we throw away the final corpus to avoid meaningless corpus filled with bos_ids, see https://github.com/jzhang38/TinyLlama/issues/83 for more details
    # builder.write_reminder()


def prepare(
    # 修改5: 更新默认路径
    source_path: Path = Path("/home/ma-user/sfs_turbo/sudetong/Datasets/slimpajama"),
    tokenizer_path: Path = Path("/home/ma-user/sfs_turbo/sudetong/checkpoints/"),
    destination_path: Path = Path("/home/ma-user/sfs_turbo/sudetong/TokenizedData"),
    chunk_size: int = 2049 * 1024,
    split: str="train",
    percentage: float = 1.0,
) -> None:
    import time
    from multiprocessing import Manager

    # 修改6: 确保输出目录存在
    destination_path.mkdir(parents=True, exist_ok=True)
    
    print(f"数据源: {source_path}")
    print(f"输出目录: {destination_path}")
    print(f"匹配模式: {slimpajama_sets[split]}")
    
    filenames = glob.glob(os.path.join(source_path, slimpajama_sets[split]), recursive=True)
    print(f"找到 {len(filenames)} 个文件")
    
    if len(filenames) == 0:
        print(f"错误: 在 {source_path} 中找不到匹配 {slimpajama_sets[split]} 的文件")
        return
    
    # 修改7: 每找到10个文件就打印一次
    for i in range(0, len(filenames), 10):
        end_idx = min(i+10, len(filenames))
        print(f"文件列表: {i+1}-{end_idx}/{len(filenames)}")
    
    filenames = filenames[:int(len(filenames) * percentage)]
    
    num_processes = min(cpu_count(), 16)  # 避免进程数超过文件数
    print(f"使用 {num_processes} 个进程处理 {len(filenames)} 个文件")
    
    chunked_filenames = np.array_split(filenames, num_processes)
    
    # 修改8: 使用Manager共享变量来收集各进程的token数量
    manager = Manager()
    result_list = manager.list()
    
    # 修改prepare_full使其能返回结果
    def prepare_full_wrapper(*args, **kwargs):
        result = prepare_full(*args, **kwargs)
        result_list.append(result)
    
    processes = []
    start_time = time.time()

    for i, subset in enumerate(chunked_filenames):
        p = Process(target=prepare_full_wrapper, args=(source_path, tokenizer_path, destination_path, chunk_size, split, list(subset), i))
        processes.append(p)
        p.start()
        print(f"启动进程 {i}，分配 {len(subset)} 个文件")

    # 修改9: 添加主进程的进度监控
    print(f"\n开始处理，总文件数: {len(filenames)}")
    print("=" * 60)
    
    for p in processes:
        p.join()
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 修改10: 计算并打印总token数
    total_tokens = sum(result_list)
    print(f"\n{'='*60}")
    print(f"处理完成!")
    print(f"总用时: {elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)")
    print(f"处理文件数: {len(filenames)}")
    print(f"总Token数量: {total_tokens:,} ({total_tokens/1e9:.2f}B)")
    print(f"{'='*60}")


if __name__ == "__main__":
    from jsonargparse import CLI
    CLI(prepare)