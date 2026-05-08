import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import os
from datetime import datetime
from output_utils import refresh_latest_shortcuts
from config import *

# --- 0. 读取和处理数据 ---
# 统一通过预置的 latest 数据获取
data_dir = LATEST_TRAIN_DATA_DIR
pre_data_dir = LATEST_PREDICTION_DIR
script_name = "02_run_map"
results_dir = get_script_output_dir(script_name)
print(f"本次输出目录: {results_dir}")

df_yearly = pd.read_csv(os.path.join(data_dir, "rf_train_data.csv"))
df_seasonal = pd.read_csv(os.path.join(data_dir, "rf_train_data_seasonal.csv"))
# 读取带有经纬度的元数据来进行关联
df_m = pd.read_csv(GLOBAL_DATA_DIR / "st_met2176_hourly_updated.csv")[['site', 'lat', 'lon']]
print(df_yearly.head())
df_yearly = pd.merge(df_yearly, df_m, on='site', how='left')
# df_seasonal = pd.merge(df_seasonal, df_m, on='site', how='left')

# 求所有年份的均值（如果是多年数据，则先对各个站点取平均代表该站点的长序列平均）
yearly_map_data = df_yearly.groupby(['site', 'lat', 'lon']).agg({'e_4': 'mean', 'e_mn': 'mean'}).reset_index()
seasonal_map_data = df_seasonal.groupby(['site', 'season', 'lat', 'lon']).agg({'e_4': 'mean', 'e_mn': 'mean'}).reset_index()

# 读取带有省级分辨率的 GeoJSON 数据
china_gdf = gpd.read_file(GLOBAL_DATA_DIR / "china_map" / "中华人民共和国_省级.geojson", encoding='utf-8')

# --- 通用绘图函数 ---
def plot_china_scatter(ax, lon, lat, color_val, title, vmin, vmax, cmap='coolwarm'):
    # 1. 主图设置 (恢复主图比例，裁掉最南端保留更好的长宽比)
    ax.add_geometries(china_gdf.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='black', linewidth=0.5, zorder=1)
    ax.set_extent([73, 135, 16, 55], crs=ccrs.PlateCarree())
    
    scatter = ax.scatter(
        lon, lat, c=color_val,
        cmap=cmap, s=10, vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5, edgecolors='black', linewidths=0.5, alpha=0.8
    )
    ax.set_title(title, fontsize=14, pad=10)
    
    # 2. 添加南海小岛/九段线插图 (放置在主图右下角)
    # [left, bottom, width, height] 相对坐标，可以微调
    axins = ax.inset_axes([0.82, 0.02, 0.16, 0.26], projection=ccrs.PlateCarree())
    axins.set_extent([105, 125, 2, 25], crs=ccrs.PlateCarree())
    # 缩小边框线及地图线的粗细
    axins.add_geometries(china_gdf.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='black', linewidth=0.3, zorder=1)
    
    # 将属于该区域内的散点同样画在小图上，缩小散点尺寸(s=3)
    axins.scatter(
        lon, lat, c=color_val,
        cmap=cmap, s=3, vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5, edgecolors='none', alpha=0.8
    )
    # 隐藏刻度标签，但保留并加粗黑色边框
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.2)
        
    return scatter

# ================= 1. 绘制年平均图 (e_4 和 e_mn 同框) =================
def plot_yearly_maps():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': ccrs.PlateCarree()})
    
    sc1 = plot_china_scatter(ax1, yearly_map_data['lon'], yearly_map_data['lat'], yearly_map_data['e_4'], 'Yearly Mean Bias (e_4)', -0.5, 0.5)
    cbar1 = plt.colorbar(sc1, ax=ax1, orientation='horizontal', pad=0.06, shrink=0.7, extend='both')
    cbar1.set_label('Mean Bias Error (℃)', fontsize=12)
    
    sc2 = plot_china_scatter(ax2, yearly_map_data['lon'], yearly_map_data['lat'], yearly_map_data['e_mn'], 'Yearly Mean Bias (e_mn)', -0.5, 0.5)
    cbar2 = plt.colorbar(sc2, ax=ax2, orientation='horizontal', pad=0.06, shrink=0.7, extend='both')
    cbar2.set_label('Mean Bias Error (℃)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'map_yearly_bias.png'), dpi=300, bbox_inches='tight')
    plt.close()

# ================= 2. 绘制季节平均图 =================
seasons = ['Spring', 'Summer', 'Autumn', 'Winter']

def plot_seasonal_maps(metric_col, title_prefix, filename_suffix, vmin, vmax):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()
    
    for i, season in enumerate(seasons):
        season_data = seasonal_map_data[seasonal_map_data['season'] == season]
        sc = plot_china_scatter(axes[i], season_data['lon'], season_data['lat'], season_data[metric_col], f'{season} - {title_prefix}', vmin, vmax)
        
    # 添加一个总体颜色条
    fig.subplots_adjust(bottom=0.1, top=0.9, left=0.1, right=0.8, wspace=0.05, hspace=0.1)
    cbar_ax = fig.add_axes([0.83, 0.15, 0.02, 0.7])  # 颜色条的 [left, bottom, width, height]
    cbar = fig.colorbar(sc, cax=cbar_ax, extend='both')
    cbar.set_label('Mean Bias Error (℃)', fontsize=14)
    
    plt.suptitle(f'Seasonal Spatial Distribution of {title_prefix}', fontsize=20, y=0.95)
    plt.savefig(os.path.join(results_dir, f'map_seasonal_{filename_suffix}.png'), dpi=300, bbox_inches='tight')
    plt.close()

# ================= 3. 绘制预测结果图 =================
def plot_prediction_maps(feature_col):
    pred_file = os.path.join(pre_data_dir, f"rf_predictions_{feature_col}.csv")
    if not os.path.exists(pred_file):
        print(f"预测文件不存在：{pred_file}，请先运行你的预测脚本。")
        return
    
    df_pred = pd.read_csv(pred_file)
    # 计算每个站点的平均真实误差和平均预测误差
    pred_map_data = df_pred.groupby('site').agg({feature_col: 'mean', f'pred_{feature_col}': 'mean'}).reset_index()
    pred_map_data = pd.merge(pred_map_data, df_m, on='site', how='left')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': ccrs.PlateCarree()})
    
    sc1 = plot_china_scatter(ax1, pred_map_data['lon'], pred_map_data['lat'], pred_map_data[feature_col], f'True Mean Bias ({feature_col})', -0.5, 0.5)
    cbar1 = plt.colorbar(sc1, ax=ax1, orientation='horizontal', pad=0.06, shrink=0.7, extend='both')
    cbar1.set_label('Mean Bias Error (℃)', fontsize=12)
    
    sc2 = plot_china_scatter(ax2, pred_map_data['lon'], pred_map_data['lat'], pred_map_data[f'pred_{feature_col}'], f'RF Predicted Mean Bias ({feature_col})', -0.5, 0.5)
    cbar2 = plt.colorbar(sc2, ax=ax2, orientation='horizontal', pad=0.06, shrink=0.7, extend='both')
    cbar2.set_label('Mean Bias Error (℃)', fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(results_dir, f'map_yearly_pred_{feature_col}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"预测数据对比图已保存至: {save_path}")

# 分别绘制 e_4 和 e_mn 的季节图
if __name__ == "__main__":
    # plot_yearly_maps()
    # plot_seasonal_maps('e_4', 'Mean Bias Error (e_4)', 'e4', -0.5, 0.5)
    # plot_seasonal_maps('e_mn', 'Mean Bias Error (e_mn)', 'emn', -0.5, 0.5)
    plot_prediction_maps('e_4')
    plot_prediction_maps('e_mn')
    refresh_latest_shortcuts(results_dir, RF_OUTPUT_DIR, script_name)

    # plot_prediction_maps()
    print("绘制流程执行完毕。")
    