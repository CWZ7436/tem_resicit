# =====================================================================
# 模块 1：环境与路径配置
# 作用：导入核心基础库，动态确定输入数据源、输出产物的版本时间戳与统一保存目录
# =====================================================================
import shutil
import pandas as pd
import numpy as np
import os
import sys
import gc
from datetime import datetime
from config import *

# 兼容之前的逻辑
original_data_path = HOURLY_DATA_PATH
output_roots = OUTPUT_DIR
script_name = "01_train_data_process"

# 直接将输出数据存放在 data 目录中
output_dir = r"E:\my_project\tem_resicit\model_Rforest\data"
os.makedirs(output_dir, exist_ok=True)

pretrain_data_path = os.path.join(output_dir, "rf_pretrain_data.csv")
train_data_path = os.path.join(output_dir, "rf_train_data.csv")
output_corr = os.path.join(output_dir, "feature_correlations.csv")
output_selected_features = os.path.join(output_dir, "selected_features.csv")
print(f"输入数据源: {original_data_path}")
print(f"本次输出目录: {output_dir}")
print(f"预训练数据路径: {pretrain_data_path}")
print(f"特征相关性矩阵路径: {output_corr}")
print(f"选中特征路径: {output_selected_features}")

# =====================================================================
# 模块 2：核心数据的加载与内存优化
# 作用：读取近 5700 万行的气象逐时大表，为防止 OOM 溢出，实施底层数据格式降级 (float64 -> float32)
# =====================================================================
print("1.正在堆区读取原始数据...")
df_raw = pd.read_csv(original_data_path)
print(f"原始数据读取完成，数据形状: {df_raw.shape}")

# 内存优化：将默认的 float64 降级为 float32，将极大释放物理连续内存的压力
float_cols = df_raw.select_dtypes(include=['float64']).columns
df_raw[float_cols] = df_raw[float_cols].astype('float32')
gc.collect() 


# =====================================================================
# 模块 3：时间戳标准化与基础异常值清理
# 作用：跨时区格式化、按日切割对齐，以及过滤掉同一个“站点-时刻”的冗余重复记录
# =====================================================================
print("2.正在进行时间对齐...")
df_raw['date'] = pd.to_datetime(df_raw['date'])
if df_raw['date'].dt.tz is None:
    df_raw['date'] = df_raw['date'].dt.tz_localize('UTC')
df_raw['date_bjt'] = df_raw['date'].dt.tz_convert('Asia/Shanghai')
df_raw['date_only'] = df_raw['date_bjt'].dt.floor('D')

print("3.正在处理重复数据...")
df_raw.drop_duplicates(subset=['site', 'date_bjt'], keep='first', inplace=True)
gc.collect()


# =====================================================================
# 模块 4：气象特征缺失值插补 (Imputation)
# 作用：排序后使用时间序列平滑插值 (interpolate)，并配合前后向填充来修补空缺传感器记录
# =====================================================================
print("4.正在处理缺失值...")
df_raw.sort_values(by=['site', 'date_bjt'], inplace=True, ignore_index=True)

# 挑选出所有非时间、非站点的气象测量数值列
features_to_imput = [col for col in df_raw.columns if col not in [
    'site', 'date', 'date_bjt', 'date_only']]

# 第一波：采用线性填充平补断点
for feature in features_to_imput:
    df_raw[feature] = df_raw.groupby('site')[feature].transform(
        lambda group: group.interpolate(method='linear', limit_direction='both'))

print("5.正在进行兜底填充...")
# 第二波：对于仍然存在的首尾缺失值，用临近值补齐
for feature in features_to_imput:
    df_raw[feature] = df_raw.groupby('site')[feature].transform(
        lambda group: group.bfill().ffill())

print("6.正在清理无效站点/行...")
# 若经过平补依旧全部为空的无效列，直接连带样本行一起删除
df_raw.dropna(subset=features_to_imput, inplace=True)
df_raw.reset_index(drop=True, inplace=True)
gc.collect()

print("7.正在检查最终全集缺失量 (应当全为0)...")
missing_before_agg = df_raw[features_to_imput].isnull().sum()


# =====================================================================
# 模块 5：核心特征按日聚合与泄漏隔离
# 作用：从小时数据聚合成"日均"数据，剥离真实 24 小时目标值，构造机器学习模拟 02/08/14/20 四定时的自变量
# =====================================================================
print("8.开始按日聚合特征 (模拟历史仅有 02,08,14,20 时的观测场景)...")
hours_4 = [2, 8, 14, 20]
df_raw['hour'] = df_raw['date_bjt'].dt.hour
df_4_times = df_raw[df_raw['hour'].isin(hours_4)]

# [自变量 1：全方位广播] 对原数据里的**每一个无差别特征**全部计算 4次定时的日均值，充当海量特征池
daily_predictors_all_mean = df_4_times.groupby(['site', 'date_only'])[features_to_imput].mean()
# 给这些海量特征均加上 "_4_mean" 后缀以免重名
daily_predictors_all_mean.columns = [f"{col}_4_mean" for col in daily_predictors_all_mean.columns]

# [自变量 2：保留特度求值] 计算必须专门使用最值（max/min）或有特殊名（T_4）的核心特征，供下方继续推演
daily_predictors_core = df_4_times.groupby(['site', 'date_only']).agg(
    T_4=('TEM', 'mean'),             # 核心基础值 T_4
    T_4_max=('TEM', 'max'),         # 从4次观测里抓出的假最高温
    T_4_min=('TEM', 'min'),         # 从4次观测里抓出的假最低温
    WIN_S_4_Max=('WIN_S_Max', 'max')  # 4次观测中抓出的最大风速
)

# [新增特征] 抓取并展开具体的 2, 8, 14, 20 时刻气温作为独立特征
tem_4_hours = df_4_times.pivot_table(
    index=['site', 'date_only'], 
    columns='hour', 
    values='TEM', 
    aggfunc='first'
)
# 重命名列名，规整为 T_02, T_08, T_14, T_20
tem_4_hours.columns = [f'T_{h:02d}' for h in tem_4_hours.columns]

# [因变量/目标值] 从真实 24小时大本营提取真相，严格防泄漏
daily_24h_data = df_raw.groupby(['site', 'date_only']).agg(
    T_24=('TEM', 'mean'),
    PRE_24_daily=('PRE_1h', 'sum'),  # 真实的24小时降水量合计 (可作特征)
    T_max_24=('TEM_Max', 'max'),    # 真实24小时日最高气温
    T_min_24=('TEM_Min', 'min')     # 真实24小时日最低气温
)

# 统一拼接四大模块：全特征均值、特定最值及T_4、单点时刻气温、目标值
df_daily = pd.concat(
    [daily_predictors_all_mean, daily_predictors_core, tem_4_hours, daily_24h_data], axis=1).reset_index()
df_daily = df_daily.dropna().reset_index(drop=True)


# =====================================================================
# 模块 6：预测目标量及强关联物理与季节特征的高阶提取
# 作用：正式结算本次项目的机器学习两组要预测的目标误差项（e_4, e_mn），并拆解正/余弦季节因子
# =====================================================================
print("9.构造目标变量 e_4, e_mn 和模拟日较差 DTR_4...")
# e_4: 目标一 => 4次定时的日均 - 全天真值 的残差
df_daily['e_4'] = df_daily['T_4'] - df_daily['T_24']
df_daily['DTR_4'] = df_daily['T_4_max'] - df_daily['T_4_min']

# T_mn & e_mn: 目标二 => 极值平均法估出的日均 及 其与全天真值的残差
df_daily['T_mn'] = (df_daily['T_max_24'] + df_daily['T_min_24']) / 2.0
df_daily['e_mn'] = df_daily['T_mn'] - df_daily['T_24']

print("10.构造时间与季节的周期性特征...")
df_daily['month'] = df_daily['date_only'].dt.month
df_daily['dayofyear'] = df_daily['date_only'].dt.dayofyear

# 正余弦化处理，解决 12月31日 与 1月1日 跨年的首尾连续性问题
# df_daily['month_sin'] = np.sin(2 * np.pi * df_daily['month'] / 12)
# df_daily['month_cos'] = np.cos(2 * np.pi * df_daily['month'] / 12)
df_daily['dayofyear_sin'] = np.sin(2 * np.pi * df_daily['dayofyear'] / 365.25)
df_daily['dayofyear_cos'] = np.cos(2 * np.pi * df_daily['dayofyear'] / 365.25)


# =====================================================================
# 模块 7：独立提取辅助绘图 (03_run_map.py) 专用的跨季度/跨年度误差大表
# 作用：从聚合出的明细表中，进一步生成地理分布散点图的基准底表并单独写盘保存
# =====================================================================
print("11.生成年度和季节总体统计误差表(用于画图)...")
df_daily['year'] = df_daily['date_only'].dt.year


def get_season(m):
    if m in [3, 4, 5]:
        return 'Spring'
    elif m in [6, 7, 8]:
        return 'Summer'
    elif m in [9, 10, 11]:
        return 'Autumn'
    else:
        return 'Winter'


df_daily['season'] = df_daily['month'].apply(get_season)

seasonal_df = df_daily.groupby(['site', 'year', 'season']).agg({
    'T_24': 'mean', 'T_4': 'mean', 'T_mn': 'mean', 'e_4': 'mean', 'e_mn': 'mean'
}).reset_index()

yearly_df = df_daily.groupby(['site', 'year']).agg({
    'T_24': 'mean', 'T_4': 'mean', 'T_mn': 'mean', 'e_4': 'mean', 'e_mn': 'mean'
}).reset_index()

seasonal_csv_path = os.path.join(output_dir, "seasonal_err.csv")
yearly_csv_path = os.path.join(output_dir, "yearly_err.csv")
seasonal_df.to_csv(seasonal_csv_path, index=False, encoding="utf-8-sig")
yearly_df.to_csv(yearly_csv_path, index=False, encoding="utf-8-sig")
print(f"  -> 发布成功: {seasonal_csv_path}")
print(f"  -> 发布成功: {yearly_csv_path}")


# =====================================================================
# 模块 8：机器学习特征池清洗与训练集（rf_train_data）打包落盘
# 作用：打印出被清洗丢弃掉的废弃特征清单用于人工复核，并将纯净带标签大表吐给模型层 (08_tree_model)
# =====================================================================
print("12.准备输出最终特征池...")
print(f"日聚合与特征提取完成! 获得日维度数据形状: {df_daily.shape}")

print("-> 正在合并经纬度与海拔特征 (lat, lon, alt) ...")
df_meta = pd.read_csv(META_DATA_PATH)[['site', 'lat', 'lon', 'alt']]
# 确保合并时 site 类型一致避免 match 失败
df_daily['site'] = df_daily['site'].astype(str)
df_meta['site'] = df_meta['site'].astype(str)
df_daily = pd.merge(df_daily, df_meta, on='site', how='left')

print("\n--- 特征丢弃与重构结果核对 ---")
original_features = set(df_raw.columns)
dropped_features = original_features - {'site'}  # site没丢
print(f"[被筛除] 也就是聚合后未将其传入 X 和 y 的原始列:")
for col in sorted(dropped_features):
    print(f"  - {col}")

print(f"\n[已保留/新生] 即将送入后续流程的新列名 (X 与 y):")
for col in sorted(df_daily.columns):
    print(f"  + {col}")

feature_list_df = pd.DataFrame({'Selected_Features': df_daily.columns})
feature_list_df.to_csv(output_selected_features, index=False)

print(f"13.保存带有基础特征的数据至: {pretrain_data_path}")
# 保留 site, date_only, year 供下游模块做时间划分等辅助功能，抛弃无关绘图列
rf_train_ready = df_daily.drop(
    columns=['season'], errors='ignore')
rf_train_ready.to_csv(pretrain_data_path, index=False)
print("保存完毕，可立即投入基线 (Baseline) 树模型的预训练与重要特征筛选环节！")


# =====================================================================
# 模块 9：最新进度（Latest）全自动覆盖挂载机制
# 作用：将上述生成的所有表格完整复刻到一个叫 latest 的固定目录，解除下游寻址的心智负担
# =====================================================================

# 流程末尾触发全局同步接力棒（已修改为直接存至 data 目录，故注释掉）
# refresh_latest_shortcuts(output_dir, RF_OUTPUT_DIR, script_name)
