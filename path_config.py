# path_config.py
import os
from pathlib import Path

# 获取基础路径并校验
base_path = os.environ.get("MuonEnvPath")
if not base_path:
    raise ValueError("请先设置环境变量 MuonEnvPath（如 export MuonEnvPath=/your/path）")
base_path = Path(base_path)

# 1. 原始数据集目录（手动下载）
DATASETS_DIR = base_path / "Datasets"
# 2. 基础模型资源目录（tokenizer/原始权重）
BASE_MODEL_DIR = base_path / "Models" / "Llama-8B"
# 3. Token化数据集目录（预处理脚本输出）
TOKENIZED_DIR = base_path / "TokenizedData"
# 4. 训练产出总目录（动态生成）
TRAIN_OUTPUT_DIR = base_path / "Results"
# 5. 训练checkpoint子目录（故障恢复用）
TRAIN_CHECKPOINT_DIR = TRAIN_OUTPUT_DIR / "checkpoints"
# 6. 训练日志子目录
TRAIN_LOG_DIR = TRAIN_OUTPUT_DIR / "logs"
# 7. 最终模型保存目录（训练完成后）
FINAL_MODEL_DIR = TRAIN_OUTPUT_DIR / "final_model"

# 自动创建所有目录（不存在则创建）
for dir_path in [
    DATASETS_DIR, BASE_MODEL_DIR, TOKENIZED_DIR,
    TRAIN_OUTPUT_DIR, TRAIN_CHECKPOINT_DIR, TRAIN_LOG_DIR, FINAL_MODEL_DIR
]:
    dir_path.mkdir(parents=True, exist_ok=True)