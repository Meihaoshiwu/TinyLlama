import os
import glob
import math
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional, Tuple, Union
import math
import lightning as L
import torch
from lightning.fabric.strategies import FSDPStrategy, XLAStrategy
from torch.utils.data import DataLoader
from functools import partial
# support running without installing as a package
wd = Path(__file__).parent.parent.resolve()
sys.path.append(str(wd))
# from apex.optimizers import FusedAdam #torch optimizer has a cuda backend, which is faster actually
from lit_gpt.model import GPT, Block, Config, CausalSelfAttention
from lit_gpt.packed_dataset import CombinedDataset, PackedDataset
from lit_gpt.speed_monitor import SpeedMonitorFabric as Monitor
from lit_gpt.speed_monitor import estimate_flops, measure_flops
from lit_gpt.utils import chunked_cross_entropy, get_default_supported_precision, num_parameters, step_csv_logger, lazy_load
from lightning.pytorch.loggers import WandbLogger
from lit_gpt import FusedCrossEntropyLoss
import random

from Muon import Muon
model_name = "tiny_LLaMA_1b"
name = "tinyllama_1b"

# 环境变量初始化===================================================================================
muon_env_path = os.environ.get("MuonEnvPath", ".")
results_dir = Path(muon_env_path) / "Results"
log_dir = Path(results_dir) / "logs"
checkpoint_dir = Path(muon_env_path) / "checkpoints"
model_config_path = Path(checkpoint_dir) / "llama3.1_8b_config.json"
tokenized_data = Path(muon_env_path) / "TokenizedData"

out_dir = Path("out") # 华为云sfs路径无法修改文件名，放在当前目录下

results_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)
# ================================================================================================

# 创建config对象,现在没有用,因为用了tinyllama1b======================================================
def load_config_from_json(json_path: Path) -> Config:
    """从 HuggingFace 格式 JSON 加载 Config"""
    import json
    
    with open(json_path, 'r') as f:
        hf_config = json.load(f)
    
    # 映射字段
    return Config(
        n_layer=hf_config['num_hidden_layers'],
        n_head=hf_config['num_attention_heads'],
        n_embd=hf_config['hidden_size'],
        block_size=hf_config['max_position_embeddings'],
        vocab_size=hf_config['vocab_size'],
        intermediate_size=hf_config['intermediate_size'],
        n_query_groups=hf_config.get('num_key_value_heads', hf_config['num_attention_heads']),
        norm_eps=hf_config.get('rms_norm_eps', 1e-5),
        rope_theta=hf_config.get('rope_theta', 10000.0),
        bias=hf_config.get('attention_bias', False),
        # lit_gpt 固定值
        rotary_percentage=1.0,
        parallel_residual=False,
        _norm_class="RMSNorm",
        _mlp_class="LLaMAMLP",
        padding_multiple=64,
    )
# ================================================================================================

# Hyperparameters
num_of_devices = 8
global_batch_size = 512
learning_rate = 4e-4
micro_batch_size = 8
max_step = 715256 * 2
warmup_steps = 2000
log_step_interval = 10
eval_iters = 100
save_step_interval = 10000
eval_step_interval = 5000

# 上面是tinyllama自带超参数，下面是我自己调整的
num_of_devices = 2
global_batch_size = 16
learning_rate = 4e-4
micro_batch_size = 4
max_step = 1000
warmup_steps = 20
log_step_interval = 50
eval_iters = 100
save_step_interval = 100
eval_step_interval = 5000


weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
min_lr = 4e-5

batch_size = global_batch_size // num_of_devices
gradient_accumulation_steps = batch_size // micro_batch_size
assert gradient_accumulation_steps > 0
warmup_iters = warmup_steps * gradient_accumulation_steps




max_iters = max_step * gradient_accumulation_steps
lr_decay_iters = max_iters
log_iter_interval = log_step_interval * gradient_accumulation_steps


# Treat all dataset equally by their size. If you want to use a different weight for a dataset, add it to the list with the weight.
train_data_config = [
    ("train_slimpajama", 1.0),
]

val_data_config = []

hparams = {k: v for k, v in locals().items() if isinstance(v, (int, float, str)) and not k.startswith("_")}

import time
optimizer_name = "muon"
timestamp = time.strftime("%Y%m%d_%H%M%S")
log_name = f"{optimizer_name}_{timestamp}"
logger = step_csv_logger(log_dir, log_name, flush_logs_every_n_steps=log_iter_interval)
# step_csv_logger会自动创建日志目录,CSVLogger 自动只写 rank 0
wandb_logger = WandbLogger(project="llama_training", name=log_name)


def setup(
    devices: int = 8,
    train_data_dir: Path = Path(tokenized_data),
    val_data_dir: Optional[Path] = None,
    precision: Optional[str] = None,
    tpu: bool = False,
    resume: Union[bool, Path] = False,
) -> None:
    precision = precision or get_default_supported_precision(training=True, tpu=tpu)

    if devices > 1:
        if tpu:
            # For multi-host TPU training, the device count for Fabric is limited to the count on a single host.
            devices = "auto"
            strategy = XLAStrategy(sync_module_states=False)
        else:
            strategy = FSDPStrategy(
                auto_wrap_policy={Block},
                activation_checkpointing_policy=None,
                state_dict_type="sharded",
                limit_all_gathers=True,
                cpu_offload=False,
                use_orig_params=True, # 保持参数具体层数和名称，避免变成一坨不可识别的东西
                timeout=timedelta(seconds=30),
            )
    else:
        strategy = "auto"

    fabric = L.Fabric(devices=devices, strategy=strategy, precision=precision, loggers=[logger, wandb_logger])
    fabric.print(hparams)
    fabric.launch(main, train_data_dir, val_data_dir, resume)
    # main(fabric, train_data_dir, val_data_dir, resume)

def inspect_model_layers(model, fabric):
    """
    检查模型层命名与维度，验证 Muon 分流逻辑是否符合预期
    """
    # 仅在主进程打印，避免屏幕被刷屏
    if fabric.global_rank != 0:
        return

    fabric.print(f"{'Parameter Name':<60} | {'Shape':<20} | {'Target Optimizer'}")
    fabric.print("-" * 100)

    muon_count = 0
    adamw_count = 0

    for name, p in model.named_parameters():
        # 这里镜像你 get_optimizer 里的逻辑
        # 注意：lit-gpt 中 Embedding 经常叫 transformer.wte 或 transformer.word_embeddings
        is_muon = p.ndim >= 2 and "embed" not in name and "head" not in name
        
        target = "MUON" if is_muon else "ADAMW"
        if is_muon:
            muon_count += 1
        else:
            adamw_count += 1

        fabric.print(f"{name:<60} | {str(list(p.shape)):<20} | {target}")

    fabric.print("-" * 40)
    fabric.print(f"总计: Muon 分配 {muon_count} 层, AdamW 分配 {adamw_count} 层")
    fabric.print("-" * 40)

def get_optimizer(optimizer_name, model, lr=1e-3, wd=0.1):
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95)
        )
    elif optimizer_name == "muon":
        muon_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name
        ]
        adamw_params = [
            p
            for name, p in model.named_parameters()
            if not (
                p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name
            )
        ]

        return Muon(
            lr=lr,
            wd=wd,
            muon_params=muon_params,
            adamw_params=adamw_params,
        )
    else:
        assert 0, "optimizer not supported"
    
def verify_sharding(model, fabric):
    fabric.barrier() # 同步
    if fabric.global_rank == 0:
        print(f"\n{'Parameter Name':<60} | {'Rank 0 Size':<12} | {'Rank 1 Size'}")
        print("-" * 90)

    for name, p in model.named_parameters():
        # 获取所有 rank 的 numel
        size_on_rank = fabric.all_gather(torch.tensor([p.numel()], device=fabric.device))

        if fabric.global_rank == 0:
            r0_size = size_on_rank[0].item()
            r1_size = size_on_rank[1].item()
            # 标记出不均匀的层
            status = " [SPLIT]" if r0_size > 0 and r1_size > 0 else " [FULL ON ONE]"
            print(f"{name:<60} | {r0_size:<12} | {r1_size:<12}{status}")
                
def main(fabric, train_data_dir, val_data_dir, resume):
    monitor = Monitor(fabric, window_size=2, time_unit="seconds", log_iter_interval=log_iter_interval)

    if fabric.global_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    config = Config.from_name(model_name)
    # 改成从json中实例化config
    # config = load_config_from_json(model_config_path)

    train_dataloader, val_dataloader = create_dataloaders(
        batch_size=micro_batch_size,
        block_size=config.block_size,
        fabric=fabric,
        train_data_dir=train_data_dir,
        val_data_dir=val_data_dir,
        seed=3407,
    )
    if val_dataloader is None:
        train_dataloader = fabric.setup_dataloaders(train_dataloader)
    else:
        train_dataloader, val_dataloader = fabric.setup_dataloaders(train_dataloader, val_dataloader)

    fabric.seed_everything(3407)  # same seed for every process to init model (FSDP)

    fabric.print(f"Loading model with {config.__dict__}")
    t0 = time.perf_counter()
    with fabric.init_module(empty_init=False):
        model = GPT(config)
        model.apply(partial(model._init_weights ,n_layer=config.n_layer))
 

    fabric.print(f"Time to instantiate model: {time.perf_counter() - t0:.02f} seconds.")
    fabric.print(f"Total parameters {num_parameters(model):,}")
    
    #optimizer = torch.optim.AdamW(
        #model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(beta1, beta2), foreach=False
    #)
    # optimizer = FusedAdam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(beta1, beta2),adam_w_mode=True)
    fabric.print(f"FSDP封装前检查检查各个层的名称和形状：")
    inspect_model_layers(model, fabric) # 查看模型各层次命名
    muon_optimizer = get_optimizer("muon", model, lr=learning_rate, wd=weight_decay)
    # 需要在FSDP接管之前就把优化器注册，这样才知道参数形状是什么
    
    model = fabric.setup(model) # 这里面FSDP接管模型
    
    verify_sharding(model, fabric)
    
    fabric.print(f"FSDP封装后再次检查各个层的名称，顺便检查use_orig_params效果")
    inspect_model_layers(model, fabric) # 查看模型各层次命名
    # --- 优雅退出 ---
    fabric.print("\n[Check Finished] 命名与形状校验完成，程序正在主动退出以节省显存。")
    # 使用 barrier 确保所有进程都打印完了再退出
    fabric.barrier()
    sys.exit(0)

    optimizer = fabric.setup_optimizers(muon_optimizer) # 替换为muon优化器

    state = {"model": model, "optimizer": optimizer, "hparams": hparams, "iter_num": 0, "step_count": 0}

    if resume is True:
        # 获取最新的checkpoint（兼容文件与目录）
        candidates = []
        for pattern in ["iter-*-ckpt.pth", "iter-*-ckpt"]:
            candidates.extend(out_dir.glob(pattern))
        if candidates:
            def extract_iter(p):
                stem = p.stem if p.suffix == '.pth' else p.name
                try:
                    return int(stem.split('-')[1])
                except:
                    return 0
            candidates.sort(key=extract_iter)
            resume = candidates[-1]
            fabric.print(f"Auto-resume from {resume}")
        else:
            resume = None
    if resume :
        fabric.print(f"Resuming training from {resume}")
        fabric.load(resume, state)

    train_time = time.perf_counter()
    train(fabric, state, train_dataloader, val_dataloader, monitor, resume)
    fabric.print(f"Training time: {(time.perf_counter()-train_time):.2f}s")
    if fabric.device.type == "cuda":
        fabric.print(f"Memory used: {torch.cuda.max_memory_allocated() / 1e9:.02f} GB")
        
# 删除旧的checkpoint======================================================================
import shutil

def delete_old_checkpoints(checkpoint_dir: Path, keep_last: int = 2):
    """
    删除旧的checkpoint文件或目录，只保留最近的keep_last个
    """
    if not checkpoint_dir.exists():
        return

    # 匹配所有可能的checkpoint路径
    paths = []
    for pattern in ["iter-*-ckpt.pth", "iter-*-ckpt"]:
        paths.extend(checkpoint_dir.glob(pattern))

    # 按迭代号分组
    iter_map = {}
    for path in paths:
        stem = path.stem if path.suffix == '.pth' else path.name
        try:
            # 格式: iter-000100-ckpt 或 iter-000100-ckpt.pth
            parts = stem.split('-')
            if len(parts) >= 2 and parts[1].isdigit():
                iter_num = int(parts[1])
                iter_map.setdefault(iter_num, []).append(path)
        except Exception:
            continue

    if not iter_map:
        return

    # 按迭代号排序
    sorted_iters = sorted(iter_map.keys())
    keep_iters = set(sorted_iters[-keep_last:])  # 要保留的迭代号

    # 删除旧的
    for iter_num, paths in iter_map.items():
        if iter_num not in keep_iters:
            for path in paths:
                try:
                    if path.is_dir():
                        shutil.rmtree(path)
                        print(f"已删除旧checkpoint目录: {path}")
                    else:
                        path.unlink()
                        print(f"已删除旧checkpoint文件: {path}")
                except Exception as e:
                    print(f"删除失败 {path}: {e}")
# 删除旧的checkpoint======================================================================

def train(fabric, state, train_dataloader, val_dataloader, monitor, resume):
    model = state["model"]
    optimizer = state["optimizer"]

    if val_dataloader is not None:
        validate(fabric, model, val_dataloader)  # sanity check

    with torch.device("meta"):
        meta_model = GPT(model.config)
        # "estimated" is not as precise as "measured". Estimated is optimistic but widely used in the wild.
        # When comparing MFU or FLOP numbers with other projects that use estimated FLOPs,
        # consider passing `SpeedMonitor(flops_per_batch=estimated_flops)` instead
        estimated_flops = estimate_flops(meta_model) * micro_batch_size
        fabric.print(f"Estimated TFLOPs: {estimated_flops * fabric.world_size / 1e12:.2f}")
        x = torch.randint(0, 1, (micro_batch_size, model.config.block_size))
        # measured_flos run in meta. Will trigger fusedRMSNorm error
        #measured_flops = measure_flops(meta_model, x)
        #fabric.print(f"Measured TFLOPs: {measured_flops * fabric.world_size / 1e12:.2f}")
        del meta_model, x

    total_lengths = 0
    total_t0 = time.perf_counter()

    if fabric.device.type == "xla":
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    
    
    initial_iter = state["iter_num"]
    curr_iter = 0
            
    loss_func = FusedCrossEntropyLoss()
    for  train_data in train_dataloader:
        # resume loader state. This is not elegant but it works. Should rewrite it in the future.
        if resume:
            if curr_iter < initial_iter:
                curr_iter += 1
                continue
            else:
                resume = False
                curr_iter = -1
                fabric.barrier()
                fabric.print("resume finished, taken {} seconds".format(time.perf_counter() - total_t0))
        if state["iter_num"] >= max_iters:
            break
        
        # determine and set the learning rate for this iteration
        lr = get_lr(state["iter_num"]) if decay_lr else learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        fabric.log("lr", lr, step=state["step_count"])

        iter_t0 = time.perf_counter()

        input_ids = train_data[:, 0 : model.config.block_size].contiguous()
        targets = train_data[:, 1 : model.config.block_size + 1].contiguous()
        is_accumulating = (state["iter_num"] + 1) % gradient_accumulation_steps != 0
        with fabric.no_backward_sync(model, enabled=is_accumulating): # 梯度累积期间无需同步，等待梯度累积步数达到目标值才同步一次
            logits = model(input_ids)
            loss = loss_func(logits, targets)
            # loss = chunked_cross_entropy(logits, targets, chunk_size=0)
            fabric.backward(loss / gradient_accumulation_steps)

        if not is_accumulating:
            fabric.clip_gradients(model, optimizer, max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            state["step_count"] += 1
        elif fabric.device.type == "xla":
            xm.mark_step()
        state["iter_num"] += 1
        # input_id: B L 
        total_lengths += input_ids.size(1)
        t1 = time.perf_counter()
 
        monitor.on_train_batch_end(
            state["iter_num"] * micro_batch_size,
            t1 - total_t0,
            # this assumes that device FLOPs are the same and that all devices have the same batch size
            fabric.world_size,
            state["step_count"],
            flops_per_batch=estimated_flops,
            lengths=total_lengths,
            train_loss = loss.item()
        )
   
        if val_dataloader is not None and not is_accumulating and state["step_count"] % eval_step_interval == 0:
            
            t0 = time.perf_counter()
            val_loss = validate(fabric, model, val_dataloader)
            t1 = time.perf_counter() - t0
            monitor.eval_end(t1)
            fabric.print(f"step {state['iter_num']}: val loss {val_loss:.4f}, val time: {t1 * 1000:.2f}ms")
            fabric.log_dict({"metric/val_loss": val_loss.item(), "total_tokens": model.config.block_size * (state["iter_num"] + 1) * micro_batch_size * fabric.world_size}, state["step_count"])
            fabric.log_dict({"metric/val_ppl": math.exp(val_loss.item()), "total_tokens": model.config.block_size * (state["iter_num"] + 1) * micro_batch_size * fabric.world_size}, state["step_count"])
            fabric.barrier()

        if not is_accumulating and state["step_count"] % save_step_interval == 0:
            checkpoint_path = out_dir / f"iter-{state['iter_num']:06d}-ckpt"
            fabric.print(f"Saving checkpoint to {str(checkpoint_path)!r}")
            fabric.save(checkpoint_path, state)
            # 删除旧的checkpoint（只在主进程执行）
            if fabric.global_rank == 0:
                delete_old_checkpoints(checkpoint_dir=out_dir)

        
@torch.no_grad()
def validate(fabric: L.Fabric, model: torch.nn.Module, val_dataloader: DataLoader) -> torch.Tensor:
    fabric.print("Validating ...")
    model.eval()

    losses = torch.zeros(eval_iters, device=fabric.device)
    for k, val_data in enumerate(val_dataloader):
        if k >= eval_iters:
            break
        input_ids = val_data[:, 0 : model.config.block_size].contiguous()
        targets = val_data[:, 1 : model.config.block_size + 1].contiguous()
        logits = model(input_ids)
        loss = chunked_cross_entropy(logits, targets, chunk_size=0)

        # loss_func = FusedCrossEntropyLoss()
        # loss = loss_func(logits, targets)
        losses[k] = loss.item()
        
    out = losses.mean()

    model.train()
    return out


def create_dataloader(
    batch_size: int, block_size: int, data_dir: Path, fabric, shuffle: bool = True, seed: int = 12345, split="train"
) -> DataLoader:
    if data_dir is None:
        return None
    datasets = []
    data_config = train_data_config if split == "train" else val_data_config
    print(f"***********data_dir={data_dir}")
    for prefix, _ in data_config:
        filenames = sorted(glob.glob(str(data_dir / f"{prefix}*")))
        random.seed(seed)
        random.shuffle(filenames)

        dataset = PackedDataset(
            filenames,
            # n_chunks control the buffer size. 
            # Note that the buffer size also impacts the random shuffle
            # (PackedDataset is an IterableDataset. So the shuffle is done by prefetch a buffer and shuffle the buffer)
            n_chunks=8,
            block_size=block_size,
            shuffle=shuffle,
            seed=seed+fabric.global_rank,
            num_processes=fabric.world_size,
            process_rank=fabric.global_rank,
        )
        datasets.append(dataset)

    if not datasets:
        raise RuntimeError(
            f"No data found at {data_dir}. Make sure you ran prepare_redpajama.py to create the dataset."
        )

    weights = [weight for _, weight in data_config]
    sum_weights = sum(weights)
    weights = [el / sum_weights for el in weights]

    combined_dataset = CombinedDataset(datasets=datasets, seed=seed, weights=weights)

    return DataLoader(combined_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

# main函数不指定val_data_dir，默认参数就是none，不创建验证集的加载器
def create_dataloaders(
    batch_size: int,
    block_size: int,
    fabric,
    train_data_dir: Path = Path("data/redpajama_sample"),
    val_data_dir: Optional[Path] = None,
    seed: int = 12345,
) -> Tuple[DataLoader, DataLoader]:
    # Increase by one because we need the next word as well
    effective_block_size = block_size + 1
    print(f"start create train_dataloader:{train_data_dir}")
    train_dataloader = create_dataloader(
        batch_size=batch_size,
        block_size=effective_block_size,
        fabric=fabric,
        data_dir=train_data_dir,
        shuffle=True,
        seed=seed,
        split="train"
    )
    # 验证集的创建，正确处理 None
    if val_data_dir is None:
        val_dataloader = None
        print(f"val_dataloader is none:{val_data_dir}")
    else:
        print(f"start create val_dataloader:{val_data_dir}")
        val_dataloader = create_dataloader(
            batch_size=batch_size,
            block_size=effective_block_size,
            fabric=fabric,
            data_dir=val_data_dir,  # 这里不能是 None
            shuffle=False,
            seed=seed,
            split="validation"
        )
    return train_dataloader, val_dataloader


# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)


if __name__ == "__main__":
    # Uncomment this line if you see an error: "Expected is_sm80 to be true, but got false"
    # torch.backends.cuda.enable_flash_sdp(False)
    torch.set_float32_matmul_precision("high")

    from jsonargparse import CLI

    CLI(setup)
