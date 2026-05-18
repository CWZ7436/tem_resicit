import os

# =====================================================================
# 路径配置
# =====================================================================
BASE_DIR = r"E:\my_project\tem_resicit"

# 通用基础数据路径
GLOBAL_DATA_DIR = os.path.join(BASE_DIR, "data")
HOURLY_DATA_PATH = os.path.join(GLOBAL_DATA_DIR, "China_Mete2000_hourly_full_2020-2022_tidy.csv")
META_DATA_PATH = os.path.join(GLOBAL_DATA_DIR, "st_met2176_hourly_updated.csv")

# Random Forest专属路径
RF_DIR = os.path.join(BASE_DIR, "model_Rforest")
DATA_DIR = os.path.join(RF_DIR, "data")       # 存放拆分好的中间数据
OUTPUT_DIR = os.path.join(RF_DIR, "output")   # 存放输出日志、图表
MODEL_DIR = os.path.join(OUTPUT_DIR, "models") # 存放保存的模型

INPUT_DATA_PATH = os.path.join(DATA_DIR, "rf_pretrain_data.csv")

# 自动创建所需目录
for d in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# =====================================================================
# 训练参数与特征配置
# =====================================================================
# 预测目标 (例如预测 4定时的真实误差 e_4)
TARGET_COL = 'e_4'

# 必然会引发数据泄漏以及属于不同目标的字段（必须从特征矩阵 X 中删除）
# 包括：真值 T_24 系列，以及时间戳对象 (date_only)，另一个目标 (e_mn)，用于汇总的 year 等
LEAKAGE_COLS = [
    'date_only', 'year', 'season', 
    'T_24', 'PRE_24_daily', 'T_max_24', 'T_min_24', 
    'e_4', 'e_mn', 'T_mn'
]

# Random Forest 参数配置
RF_PARAMS = {
    'n_estimators': 200,   
    'max_depth': 12,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'max_features': 0.8,
    'random_state': 42,
    'n_jobs': -1  # 调用所有 CPU 核心
}
