import os
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from sklearn.metrics import r2_score
from config import *

# 解决画图时中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# 地图及其站点元数据路径 (直接使用项目根目录下的公共数据)
META_DATA_PATH = os.path.join(BASE_DIR, "data", "st_met2176_hourly_updated.csv")
CHINA_GEOJSON = os.path.join(BASE_DIR, "data", "china_map", "中华人民共和国省级.geojson")

def compute_station_r2(df_pred):
    """传入包含 site, y_true, y_pred 的 dataframe，按站点计算 R²"""
    records = []
    # 强转回 object/int
    if df_pred['site'].dtype.name == 'category':
        df_pred['site'] = df_pred['site'].astype(str)
        
    for site, group in df_pred.groupby('site'):
        if len(group) < 2:
            continue
        try:
            station_r2 = r2_score(group['y_true'], group['y_pred'])
        except ValueError:
            station_r2 = np.nan
        records.append({'site': site, 'r2': station_r2})
    return pd.DataFrame(records)

def plot_china_scatter(ax, china_gdf, lon, lat, color_val, size_val, title, vmin, vmax, cmap='YlGnBu'):
    # 绘制基础中国底图
    ax.add_geometries(
        china_gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=0.5,
        zorder=1,
    )
    ax.set_extent([73, 135, 16, 55], crs=ccrs.PlateCarree())

    # 动态缩放散点大小，确保 R2 散点可读性
    scaled_sizes = np.clip(size_val, 0, 1) * 45 + 5

    scatter = ax.scatter(
        lon, lat,
        c=color_val, cmap=cmap,
        s=scaled_sizes,
        vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5, edgecolor='black', linewidth=0.4, alpha=0.85
    )
    ax.set_title(title, fontsize=14, pad=10)

    # ==== 绘制右下角的南海诸岛小窗地图 ====
    axins = ax.inset_axes([0.82, 0.02, 0.16, 0.26], projection=ccrs.PlateCarree())
    axins.set_extent([105, 125, 2, 25], crs=ccrs.PlateCarree())
    axins.add_geometries(
        china_gdf.geometry,
        crs=ccrs.PlateCarree(), facecolor='none', edgecolor='black',
        linewidth=0.3, zorder=1,
    )
    
    inset_sizes = np.clip(size_val, 0, 1) * 8 + 2
    axins.scatter(
        lon, lat,
        c=color_val, cmap=cmap,
        s=inset_sizes,
        vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5, edgecolors='none', alpha=0.85
    )
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.2)

    return scatter

def main():
    print("="*50)
    print(" 模块 4: 全国站点 R² 空间分布绘图 (Random Forest)")
    print("="*50)
    
    if not os.path.exists(META_DATA_PATH):
        raise FileNotFoundError(f"找不到站点元数据: {META_DATA_PATH}")
    if not os.path.exists(CHINA_GEOJSON):
        raise FileNotFoundError(f"找不到中国地图数据: {CHINA_GEOJSON}")

    print("1. 载入模型及测试集进行推理计算...")
    with open(os.path.join(DATA_DIR, "X_test.pkl"), 'rb') as f:
        X_test = pickle.load(f)
    with open(os.path.join(DATA_DIR, "y_test.pkl"), 'rb') as f:
        y_test = pickle.load(f)
        
    model = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))
    
    # 推理时剔除预留给分析用的 site 列
    test_features = [col for col in X_test.columns if col != 'site']
    y_pred = model.predict(X_test[test_features])
    
    if 'site' not in X_test.columns:
        raise ValueError("X_test 中找不到 'site' 列，无法按照站点进行 R² 分布计算。")
        
    df_pred = pd.DataFrame({
        'site': X_test['site'].values,
        'y_true': y_test.values,
        'y_pred': y_pred
    })
    
    print("2. 正在分组计算全国各类气象站 R²...")
    df_r2 = compute_station_r2(df_pred)
    df_r2['site'] = df_r2['site'].astype(str)
    
    df_meta = pd.read_csv(META_DATA_PATH)[['site', 'lat', 'lon']]
    df_meta['site'] = df_meta['site'].astype(str)
    
    df_plot = pd.merge(df_r2, df_meta, on='site', how='left').dropna(subset=['lat', 'lon'])
    
    if df_plot.empty:
        print("[错误] 未能成功利用 site 匹配到足够的经纬度坐标。")
        return
        
    mean_r2 = df_plot['r2'].mean(skipna=True)
    print(f"站点数量: {len(df_plot)} 个，全国平均 R²: {mean_r2:.4f}")

    print("3. 正在绘制地图...")
    china_gdf = gpd.read_file(CHINA_GEOJSON, encoding='utf-8')
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 8), subplot_kw={'projection': ccrs.PlateCarree()})
    sc = plot_china_scatter(
        ax=ax,
        china_gdf=china_gdf,
        lon=df_plot['lon'],
        lat=df_plot['lat'],
        color_val=df_plot['r2'],
        size_val=df_plot['r2'],
        title=f"Random Forest {TARGET_COL} 拟合优度 R² 空间分布",
        vmin=0.0,
        vmax=1.0,
        cmap='YlGnBu'
    )
    
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.06, shrink=0.75, extend='both')
    cbar.set_label('R² 决定系数', fontsize=12)

    # ==== 绘制左下角 R² 占比条形图槽 (Inset Histogram) ====
    ax_hist = ax.inset_axes([0.02, 0.1, 0.15, 0.25])
    r2_data = df_plot['r2'].dropna()
    bins = [-np.inf, 0, 0.2, 0.4, 0.6, 0.8, 1.0, np.inf]
    labels = ['<0', '0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1', '>1']
    cats = pd.cut(r2_data, bins=bins, labels=labels)
    counts = cats.value_counts(normalize=True).sort_index() * 100
    
    cmap_ins = plt.get_cmap('YlGnBu')
    bin_centers = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    colors = [cmap_ins(v) for v in bin_centers]
    
    x_pos = np.arange(len(labels))
    ax_hist.bar(x_pos, counts.values, color=colors, edgecolor='black', linewidth=0.5)
    ax_hist.set_xticks(x_pos)
    ax_hist.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax_hist.tick_params(axis='y', labelsize=7)
    ax_hist.set_title('R² 分布频次 (%)', fontsize=9, pad=5)
    ax_hist.grid(axis='y', linestyle='--', alpha=0.5)
    ax_hist.patch.set_alpha(0.85)

    ax.text(
        0.02, 0.03,
        f"Mean R² = {mean_r2:.4f}",
        transform=ax.transAxes,
        fontsize=12,
        bbox={
            'boxstyle': 'round,pad=0.3', 'facecolor': 'white',
            'alpha': 0.85, 'edgecolor': 'gray'
        },
        zorder=20,
    )

    plt.tight_layout()
    map_save_path = os.path.join(OUTPUT_DIR, f"rf_map_station_r2_{TARGET_COL}.png")
    plt.savefig(map_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    csv_save_path = os.path.join(OUTPUT_DIR, f"rf_station_r2_stats_{TARGET_COL}.csv")
    df_plot.to_csv(csv_save_path, index=False, encoding='utf-8-sig')
    
    print(f"站点级 R² 平均误差表格已保存至: {csv_save_path}")
    print(f"渲染生成完成! 全国 R² 分布地图已保存至: {map_save_path}")

if __name__ == "__main__":
    main()