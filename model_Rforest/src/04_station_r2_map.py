import os
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from sklearn.metrics import r2_score
from output_utils import refresh_latest_shortcuts
from config import *

station_meta_file = META_DATA_PATH
china_geojson = GLOBAL_DATA_DIR / "china_map" / "中华人民共和国_省级.geojson"

def find_latest_eval_prediction():
    # 上游 03 的产物
    eval_dir = LATEST_OUTPUT_DIR / "03_R2_evaluate"
    pattern = os.path.join(eval_dir, "predictions_with_r2.csv")
    candidates = glob.glob(pattern)
    if not candidates:
        raise FileNotFoundError(f"未找到评估输出 predictions_with_r2.csv: {pattern}")
    return max(candidates, key=os.path.getmtime)


def load_data(pred_file):
    if not os.path.exists(pred_file):
        raise FileNotFoundError(f"预测结果文件不存在: {pred_file}")
    if not os.path.exists(station_meta_file):
        raise FileNotFoundError(f"站点元数据文件不存在: {station_meta_file}")
    if not os.path.exists(china_geojson):
        raise FileNotFoundError(f"中国地图文件不存在: {china_geojson}")

    df_pred = pd.read_csv(pred_file)
    df_meta = pd.read_csv(station_meta_file)[['site', 'lat', 'lon']]
    china_gdf = gpd.read_file(china_geojson, encoding='utf-8')
    return df_pred, df_meta, china_gdf


def compute_station_r2(df_pred, target_col, pred_col):
    records = []
    for site, group in df_pred.groupby('site'):
        if len(group) < 2:
            continue

        y_true = group[target_col]
        y_pred = group[pred_col]

        try:
            station_r2 = r2_score(y_true, y_pred)
        except ValueError:
            station_r2 = np.nan

        records.append({'site': site, 'r2': station_r2})

    return pd.DataFrame(records)


def plot_china_scatter(ax, china_gdf, lon, lat, color_val, title, vmin, vmax, cmap='YlGnBu'):
    ax.add_geometries(
        china_gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=0.5,
        zorder=1,
    )
    ax.set_extent([73, 135, 16, 55], crs=ccrs.PlateCarree())

    scatter = ax.scatter(
        lon,
        lat,
        c=color_val,
        cmap=cmap,
        s=18,
        vmin=vmin,
        vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5,
        edgecolors='black',
        linewidths=0.4,
        alpha=0.85,
    )
    ax.set_title(title, fontsize=14, pad=10)

    axins = ax.inset_axes([0.82, 0.02, 0.16, 0.26], projection=ccrs.PlateCarree())
    axins.set_extent([105, 125, 2, 25], crs=ccrs.PlateCarree())
    axins.add_geometries(
        china_gdf.geometry,
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=0.3,
        zorder=1,
    )
    axins.scatter(
        lon,
        lat,
        c=color_val,
        cmap=cmap,
        s=4,
        vmin=vmin,
        vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=5,
        edgecolors='none',
        alpha=0.85,
    )
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.2)

    return scatter


def plot_station_r2_map(df_pred, df_meta, china_gdf, target_col, pred_col, title, save_name, results_dir):
    df_r2 = compute_station_r2(df_pred, target_col, pred_col)
    if df_r2.empty:
        print(f"{target_col} 的站点级 R² 为空，无法绘图。")
        return

    df_plot = pd.merge(df_r2, df_meta, on='site', how='left').dropna(subset=['lat', 'lon'])
    if df_plot.empty:
        print(f"{target_col} 合并经纬度后为空，无法绘图。")
        return

    mean_r2 = df_plot['r2'].mean(skipna=True)

    df_plot.to_csv(
        os.path.join(results_dir, f"station_r2_{target_col}.csv"),
        index=False,
        encoding='utf-8-sig',
    )

    fig, ax = plt.subplots(1, 1, figsize=(14, 8), subplot_kw={'projection': ccrs.PlateCarree()})
    sc = plot_china_scatter(
        ax,
        china_gdf,
        df_plot['lon'],
        df_plot['lat'],
        df_plot['r2'],
        title,
        vmin=0.0,
        vmax=1.0,
        cmap='YlGnBu',
    )
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.06, shrink=0.75, extend='both')
    cbar.set_label('R²', fontsize=12)

    ax.text(
        0.02,
        0.03,
        f"Mean R² = {mean_r2:.4f}",
        transform=ax.transAxes,
        fontsize=12,
        bbox={
            'boxstyle': 'round,pad=0.3',
            'facecolor': 'white',
            'alpha': 0.85,
            'edgecolor': 'gray',
        },
        zorder=20,
    )

    plt.tight_layout()
    save_path = os.path.join(results_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"{target_col} 站点级 R² 图已保存至: {save_path}")
    print(f"{target_col} 站点级平均 R²: {mean_r2:.4f}")


def main():
    script_name = "04_station_r2_map"
    results_dir = get_script_output_dir(script_name)
    print(f"本次输出目录: {results_dir}")
    pred_file = find_latest_eval_prediction()
    print(f"读取评估输入文件: {pred_file}")
    df_pred, df_meta, china_gdf = load_data(pred_file)

    required_cols = ['site', 'e_4', 'e_4_pred', 'e_mn', 'e_mn_pred']
    missing_cols = [c for c in required_cols if c not in df_pred.columns]
    if missing_cols:
        raise ValueError(f"预测结果缺少必要列: {missing_cols}")

    plot_station_r2_map(
        df_pred,
        df_meta,
        china_gdf,
        target_col='e_4',
        pred_col='e_4_pred',
        title='Station-wise R² of e_4',
        save_name='map_station_r2_e4.png',
        results_dir=results_dir,
    )
    plot_station_r2_map(
        df_pred,
        df_meta,
        china_gdf,
        target_col='e_mn',
        pred_col='e_mn_pred',
        title='Station-wise R² of e_mn',
        save_name='map_station_r2_emn.png',
        results_dir=results_dir,
    )

    refresh_latest_shortcuts(results_dir, RF_OUTPUT_DIR, script_name)


if __name__ == '__main__':
    main()