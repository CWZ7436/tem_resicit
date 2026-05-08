import os
from pathlib import Path

# 1. 动态获取当前 config.py 的绝对路径，并向上推导出项目根目录
# __file__ 定位到 src/config.py
# parent 一层是 src
# parent 两层是 model_Rforest
# parent 三层是 tem_resicit (整个项目的根)
SRC_DIR = Path(__file__).resolve().parent
RF_DIR = SRC_DIR.parent
ROOT_DIR = RF_DIR.parent

# 2. 统一配置各大目录的绝对路径
# tem_resicit 层级的通用数据
GLOBAL_DATA_DIR = ROOT_DIR / "data"

# model_Rforest 层级的输入输出
RF_DATA_DIR = RF_DIR / "data"
RF_OUTPUT_DIR = RF_DIR / "output"
RF_RESULTS_DIR = RF_DIR / "results"
RF_MODELS_DIR = RF_DIR / "models"

# 3. 具体的重要文件路径
HOURLY_DATA_PATH = GLOBAL_DATA_DIR / "China_Mete2000_hourly_full_2020-2022_tidy.csv"
META_DATA_PATH = GLOBAL_DATA_DIR / "st_met2176_hourly_updated.csv"

# =====================================================================
# 版本控制与统一下游调度体系
# =====================================================================
version = "v3"  # <--- 请在这里手动修改你要定义的版本号 (如 "v1", "v2", "v3"...)

# 按照 output/version/脚本名 的标准结构生成父目录
VERSION_OUTPUT_DIR = RF_OUTPUT_DIR / version
LATEST_OUTPUT_DIR = RF_OUTPUT_DIR / "latest"

# 统一供下游脚本引用的上游"latest"数据快捷路径
LATEST_TRAIN_DATA_DIR = LATEST_OUTPUT_DIR / "01_train_data_process"
LATEST_TREE_MODELS_DIR = LATEST_OUTPUT_DIR / "06_tree_model"
LATEST_PREDICTION_DIR = LATEST_TREE_MODELS_DIR / "prediction"

def get_script_output_dir(script_name):
    """根据统一规范 output/version/script_name 获取专属输出目录并创建"""
    out_dir = VERSION_OUTPUT_DIR / script_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir
