import os
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import *

# 解决画图时中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False 

def main():
    print("="*50)
    print(" 模块 3: 模型验证与特性评估 (Random Forest)")
    print("="*50)
    
    # 1. 载入测试集
    print("1. 正在加载测试集数据与训练好的模型...")
    with open(os.path.join(DATA_DIR, "X_test.pkl"), 'rb') as f:
        X_test = pickle.load(f)
    with open(os.path.join(DATA_DIR, "y_test.pkl"), 'rb') as f:
        y_test = pickle.load(f)
        
    # 载入 Random Forest 模型
    model_path = os.path.join(MODEL_DIR, "rf_model.joblib")
    model = joblib.load(model_path)
    
    # 2. 模型推理 (剔除预留的 site 验证列)
    print("2. 正在进行推理预测...")
    test_features = [col for col in X_test.columns if col != 'site']
    y_pred = model.predict(X_test[test_features])
    
    # 3. 误差评估
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- 【Random Forest 测试集评估结果】 ---")
    print(f"目标变量: {TARGET_COL}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")
    print("----------------------------------\n")
    
    # 4. 绘制特征重要性 (Feature Importance)
    print("3. 正在生成特征重要性图表(Feature Importance)...")
    
    importances = model.feature_importances_
    feature_names = model.feature_names_in_
    df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances * 100})
    # 取 Top 20 进行从小到大排序 (水平条形图默认从下往上画)
    df_imp = df_imp.sort_values(by='importance', ascending=True).tail(20)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(df_imp['feature'], df_imp['importance'], height=0.5, color='#1f77b4', edgecolor='black', linewidth=0.5)
    
    ax.set_title("Random Forest Top 20 特征重要性", fontsize=16)
    ax.set_xlabel("重要性占比 (%)", fontsize=12)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    
    for i, v in enumerate(df_imp['importance']):
        ax.text(v + 0.3, i, f"{v:.2f}%", va='center', fontsize=10)
    
    img_save_path = os.path.join(OUTPUT_DIR, f"rf_feature_importance_{TARGET_COL}.png")
    plt.tight_layout()
    plt.savefig(img_save_path, dpi=300)
    plt.close()
    print(f"图表已生成并保存在: {img_save_path}")

    # 5. 绘制预测残差直方图
    print("4. 正在生成残差分布直方图(Residual Histogram)...")
    residuals = y_test - y_pred
    
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, bins=50, kde=True, color='teal', edgecolor='black', stat='percent')
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error (0 误差)')
    
    plt.title(f'Random Forest 预测残差分布 - {TARGET_COL}', fontsize=16)
    plt.xlabel('预测误差 (Actual - Predicted)', fontsize=12)
    plt.ylabel('频次 (%)', fontsize=12)
    plt.legend()
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
    
    lower_bound = np.percentile(residuals, 0.5)
    upper_bound = np.percentile(residuals, 99.5)
    max_bound = max(abs(lower_bound), abs(upper_bound)) * 1.1
    max_bound = 1.0 if max_bound < 1.0 else max_bound
    plt.xlim(-max_bound, max_bound)
    
    hist_save_path = os.path.join(OUTPUT_DIR, f"rf_residual_hist_{TARGET_COL}.png")
    plt.tight_layout()
    plt.savefig(hist_save_path, dpi=300)
    plt.close()
    print(f"图表已生成并保存在: {hist_save_path}")

    # 6. 绘制预测值 vs 真实值 散点图(蜂窝图)
    print("5. 正在生成真实值 vs 预测值密度图 (True vs Pred Scatter)...")
    plt.figure(figsize=(8, 8))
    hb = plt.hexbin(y_test, y_pred, gridsize=50, cmap='Blues', mincnt=1)
    
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Ideal Fit (y=x)')
    
    cb = plt.colorbar(hb, label='log10(N)')
    cb.set_label('Count in bin')
    plt.title(f'Random Forest 真值 vs 预测值 - {TARGET_COL}', fontsize=16)
    plt.xlabel('真实值 (y_test)', fontsize=12)
    plt.ylabel('预测值 (y_pred)', fontsize=12)
    plt.legend()
    
    scatter_save_path = os.path.join(OUTPUT_DIR, f"rf_scatter_pred_vs_true_{TARGET_COL}.png")
    plt.tight_layout()
    plt.savefig(scatter_save_path, dpi=300)
    plt.close()
    print(f"图表已生成并保存在: {scatter_save_path}")

if __name__ == "__main__":
    main()