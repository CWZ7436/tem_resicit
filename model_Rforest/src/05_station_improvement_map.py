import os
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from config import *

# 解决画图时中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

# 地图及其站点元数据路径
META_DATA_PATH = os.path.join(BASE_DIR, "data", "st_met2176_hourly_updated.csv")
CHINA_GEOJSON = os.path.join(BASE_DIR, "data", "china_map", "中华人民共和国省级.geojson")

def compute_station_improvement(df_pred):
    """
    计算基于 MAE(平均绝对误差) 的精确度提升率
    传入包含 site, y_true (原始误差e_4), y_pred (模型预测的误差修正量) 的 dataframe
    """
    records = []
    if df_pred['site'].dtype.name == 'category':
        df_pred['site'] = df_pred['site'].astype(str)
        
    for site, group in df_pred.groupby('site'):
        if len(group) < 2:
            continue
            
        y_true = group['y_true'].values # 原始的偏差 e_4
        y_pred = group['y_pred'].values # 模型给出的修正值
        
        orig_mae = np.mean(np.abs(y_true))
        corr_mae = np.mean(np.abs(y_true - y_pred))
        
        imp_abs = orig_mae - corr_mae
        imp_rate = (imp_abs / orig_mae * 100) if orig_mae != 0 else 0
        
        records.append({
            'site': site, 
            'orig_mae': orig_mae,
            'corr_mae': corr_mae,
            'imp_abs': imp_abs,
            'imp_rate': imp_rate
        })
    return pd.DataFrame(records)

def plot_china_scatter(ax, china_gdf, lon, lat, color_val, size_val, title, vmin, vmax, cmap='RdYlGn'):
    ax.add_geometries(
        china_gdf.geometry, crs=ccrs.PlateCarree(),
        facecolor='none', edgecolor='black', linewidth=0.5, zorder=1,
    )
    ax.set_extent([73, 135, 16, 55], crs=ccrs.PlateCarree())

    # 动态缩放散点大小
    scaled_sizes = np.clip((size_val - vmin) / (vmax - vmin), 0, 1) * 45 + 5

    scatter = ax.scatter(
        lon, lat, c=color_val, cmap=cmap, s=scaled_sizes,
        vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(),
        zorder=5, edgecolor='black', linewidth=0.4, alpha=0.85
    )
    ax.set_title(title, fontsize=14, pad=10)

    # ==== 绘制右下角的南海诸岛小窗地图 ====
    axins = ax.inset_axes([0.82, 0.02, 0.16, 0.26], projection=ccrs.PlateCarree())
    axins.set_extent([105, 125, 2, 25], crs=ccrs.PlateCarree())
    axins.add_geometries(
        china_gdf.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='black',
        linewidth=0.3, zorder=1,
    )
    
    inset_sizes = np.clip((size_val - vmin) / (vmax - vmin), 0, 1) * 8 + 2
    axins.scatter(
        lon, lat, c=color_val, cmap=cmap, s=inset_sizes,
        vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(),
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
    print(" 模块 5: 模型修正效果 (精确度提升率) 空间分布热力图 (Random Forest)")
    print("="*50)

    print("1. 载入模型及测试集进行推理计算...")
    with open(os.path.join(DATA_DIR, "X_test.pkl"), 'rb') as f:
        X_test = pickle.load(f)
    with open(os.path.join(DATA_DIR, "y_test.pkl"), 'rb') as f:
        y_test = pickle.load(f)
        
    model = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))
    
    test_features = [col for col in X_test.columns if col != 'site']
    y_pred = model.predict(X_test[test_features])
    
    df_pred = pd.DataFrame({
        'site': X_test['site'].values,
        'y_true': y_test.values,
        'y_pred': y_pred
    })
    
    # === 计算全国视角的总体提升率 ===
    global_orig_mae = np.mean(np.abs(df_pred['y_true']))
    global_corr_mae = np.mean(np.abs(df_pred['y_true'] - df_pred['y_pred']))
    global_imp_rate = (global_orig_mae - global_corr_mae) / global_orig_mae * 100
    
    print("\n--- 【全国总体精度提升评估】 ---")
    print(f"修正前原始 MAE : {global_orig_mae:.4f} ℃")
    print(f"RF修正后 MAE : {global_corr_mae:.4f} ℃")
    print(f"总体绝对提升   : {global_orig_mae - global_corr_mae:.4f} ℃")
    print(f"总体精度提升率 : {global_imp_rate:.2f} %")
    print("--------------------------------\n")
    
    print("2. 正在分组计算各站点精度提升率...")
    df_imp = compute_station_improvement(df_pred)
    df_imp['site'] = df_imp['site'].astype(str)
    
    df_meta = pd.read_csv(META_DATA_PATH)[['site', 'lat', 'lon']]
    df_meta['site'] = df_meta['site'].astype(str)
    
    df_plot = pd.merge(df_imp, df_meta, on='site', how='left').dropna(subset=['lat', 'lon'])
    mean_imp_rate = df_plot['imp_rate'].mean()
    
    print(f"成功合并经纬度地图站点数: {len(df_plot)} 个，站点平均提升率: {mean_imp_rate:.2f}%")

    print("3. 正在绘制提升率 (Improvement Rate) 热力图...")
    china_gdf = gpd.read_file(CHINA_GEOJSON, encoding='utf-8')
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 8), subplot_kw={'projection': ccrs.PlateCarree()})
    
    vmin = -10.0
    vmax = 80.0
    
    sc = plot_china_scatter(
        ax=ax, china_gdf=china_gdf, lon=df_plot['lon'], lat=df_plot['lat'],
        color_val=df_plot['imp_rate'], size_val=df_plot['imp_rate'],
        title=f"Random Forest {TARGET_COL} 偏差修正精确度提升率空间分布",
        vmin=vmin, vmax=vmax, cmap='RdYlGn'  
    )
    
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.06, shrink=0.75, extend='both')
    cbar.set_label('精度提升率 Improvement Rate (%)', fontsize=12)

    ax_hist = ax.inset_axes([0.02, 0.1, 0.15, 0.25])
    imp_data = df_plot['imp_rate'].dropna()
    bins = [-np.inf, 0, 20, 40, 60, 80, np.inf]
    labels = ['负优化(<0)', '0-20%', '20-40%', '40-60%', '60-80%', '>80%']
    cats = pd.cut(imp_data, bins=bins, labels=labels)
    counts = cats.value_counts(normalize=True).sort_index() * 100
    
    cmap_ins = plt.get_cmap('RdYlGn')
    bin_centers = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    colors = [cmap_ins(v) for v in bin_centers]
    
    x_pos = np.arange(len(labels))
    ax_hist.bar(x_pos, counts.values, color=colors, edgecolor='black', linewidth=0.5)
    ax_hist.set_xticks(x_pos)
    ax_hist.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax_hist.tick_params(axis='y', labelsize=7)
    ax_hist.axvline(x=0.5, color='red', linestyle='--', linewidth=1) 
    ax_hist.set_title('提升率频次 (%)', fontsize=9, pad=5)
    ax_hist.grid(axis='y', linestyle='--', alpha=0.5)
    ax_hist.patch.set_alpha(0.85)

    ax.text(
        0.02, 0.03,
        f"Global Improvement: {global_imp_rate:.1f}%\nMean Site Improvement: {mean_imp_rate:.1f}%",
        transform=ax.transAxes, fontsize=10,
        bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white', 'alpha': 0.85, 'edgecolor': 'gray'},
        zorder=20,
    )

    plt.tight_layout()
    map_save_path = os.path.join(OUTPUT_DIR, f"rf_map_improvement_rate_{TARGET_COL}.png")
    plt.savefig(map_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    csv_save_path = os.path.join(OUTPUT_DIR, f"rf_station_improvement_stats_{TARGET_COL}.csv")
    df_plot.to_csv(csv_save_path, index=False, encoding='utf-8-sig')
    
    print(f"各站点精确度提升率统计表格已保存至: {csv_save_path}")
    print(f"渲染生成完成! 精度提升率热力图已保存至: {map_save_path}")

if __name__ == "__main__":
    main()