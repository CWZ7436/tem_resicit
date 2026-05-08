import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
# import geopandas as gpd
import os
from datetime import datetime
from output_utils import refresh_latest_shortcuts
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from config import *
# --- 0. 路径配置 ---
script_name = "05_plot_residual_hist"
results_dir = get_script_output_dir(script_name)
print(f"本次输出目录: {results_dir}")

# 读取预测结果数据
pred_path = LATEST_PREDICTION_DIR / "rf_predictions_e_4.csv"
df_pred = pd.read_csv(pred_path)
df_pred['residual'] = df_pred['e_4'] - df_pred['pred_e_4']

# 画直方图和核密度估计线(KDE)
sns.histplot(df_pred['residual'], bins=50, kde=True,
             color='teal', edgecolor='black',stat='percent')

# 画一条 0 误差的参考线 (完美的预测误差应该是0)
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')

plt.title(
    f'e_4_residual - Version{version}', fontsize=16)
plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.legend()
plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
plt.tight_layout()

# 1. 计算出第 0.5% 和 99.5% 的误差值（抛弃最极端的 1% 离群点）
lower_bound = np.percentile(df_pred['residual'], 0.5)
upper_bound = np.percentile(df_pred['residual'], 99.5)

# 2. 为了美观，找出绝对值最大的边界，强制让图表关于 0 对称

plt.xlim(-1.0, 1.0)
# 保存图片
plt.savefig(os.path.join(
    results_dir, f'residual_hist_e_4_{version}.png'), dpi=300)
plt.close()
refresh_latest_shortcuts(results_dir, RF_OUTPUT_DIR, script_name)
