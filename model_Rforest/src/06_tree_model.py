import os
import glob
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, StratifiedKFold

from output_utils import refresh_latest_shortcuts
from config import *

def train_and_save_model(df, target_col, version, run_output_dir):
    model_save_path = os.path.join(run_output_dir,"models", f"rf_model_{target_col}.pkl")
    fig_save_path = os.path.join(run_output_dir, "figures", f"feature_importance_{target_col}.png")
    metrics_save_path = os.path.join(run_output_dir, "prediction", f"evaluation_metrics_{target_col}.json")
    pred_dir = os.path.join(run_output_dir, "prediction")
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(fig_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(metrics_save_path), exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    # 1. 拦截基础标识列：不再把这些作为特征输入给随机森林
    # 'site' 是绝对不能进特征的高级标识符，否则会导致严重的过拟合
    base_drop_cols = ['site', 'date', 'date_bjt', 'date_only', 'e_4', 'e_mn', 
                      'T_24', 'T_max_24', 'T_min_24', 'PRE_24_daily', 'T_mn','dayofyear']

    X = df.drop(columns=[c for c in base_drop_cols if c in df.columns], errors='ignore')
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0) 
    y = df[target_col]

    print(f"\n[{target_col}] 正在进行全特征初筛训练 (获取Feature Importance)...")
    # 先用较浅的树快速过一遍全量特征
    rf_selector = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
    rf_selector.fit(X, y) # 这里的目的是为了获取全量特征的重要度评分，而不是最终模型的性能表现，所以不需要过拟合地调参

    importances = rf_selector.feature_importances_
    imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)

    print(f"\n=======================================================")
    print(f"            {target_col} 全量特征重要度排行榜 (ALL FEATURES)        ")
    print(f"=======================================================")
    print(imp_df.to_string(index=False))
    print(f"=======================================================\n")

    # 根据 Feature Importance 进行特征筛选（丢弃那些几乎没贡献的，比如重要度 < 0.001 即贡献不足0.1%的）
    importance_threshold = 0.001
    selected_features = imp_df[imp_df['Importance'] >= importance_threshold]['Feature'].tolist()
    dropped_features = imp_df[imp_df['Importance'] < importance_threshold]['Feature'].tolist()
    
    core_feats = ['T_4', 'DTR_4','dayofyear_sin', 'dayofyear_cos']
    for f in core_feats:
        if f in X.columns and f not in selected_features:
            selected_features.append(f)

    X = X[selected_features]

    print(f"\n=== {target_col} Feature selection completed ===")
    print(f"Importance Threshold: {importance_threshold}")
    print(f"Total initial features: {len(imp_df)}")
    print(f"Dropped ({len(dropped_features)}): {dropped_features}")
    print(f"Selected ({len(selected_features)}): {selected_features}")
    
    # ==== 将筛选后的特征保存为正式训练数据集 ====
    cols_to_save = [c for c in df.columns if c in base_drop_cols or c in selected_features]
    final_train_df = df[cols_to_save]
    saved_train_data_path = os.path.join(LATEST_TRAIN_DATA_DIR, f"rf_train_data_{target_col}.csv")
    final_train_df.to_csv(saved_train_data_path, index=False, encoding='utf-8-sig')
    print(f"\n[保存] 筛选后的正式训练数据集已经保存至:\n => {saved_train_data_path}")
    
    # 在进行数据划分和训练前暂停，让您可以检查具体特征
    # input("\n[暂停] 请检查上方打印的特征重要度与筛选结果。按回车键(Enter)继续进行正式训练，或按 Ctrl+C 终止...")
    
    # 引入并使用 Stratified K-Fold (分层交叉验证)
    bins = np.linspace(y.min(), y.max(), 10)
    y_binned = np.digitize(y, bins)
    
    print("\n[Cross-Validation] 开启 Stratified K-Fold 交叉验证模式 (K=5) ...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 记录每个样本当它作为测试集(Out-Of-Fold)时的预测值
    oof_predictions = np.zeros(len(X))
    r2_scores = []
    rmse_scores = []
    mae_scores = []
    
    X_vals = X.values
    y_vals = y.values
    
    fold = 1
    for train_idx, test_idx in skf.split(X_vals, y_binned):
        print(f"  -> 正在训练 Fold {fold}/5 ...")
        X_tr, X_val = X_vals[train_idx], X_vals[test_idx]
        y_tr, y_val = y_vals[train_idx], y_vals[test_idx]
        
        rf_fold = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42)
        rf_fold.fit(X_tr, y_tr)
        
        val_preds = rf_fold.predict(X_val)
        oof_predictions[test_idx] = val_preds
        
        fold_r2 = r2_score(y_val, val_preds)
        fold_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
        fold_mae = mean_absolute_error(y_val, val_preds)
        
        r2_scores.append(fold_r2)
        rmse_scores.append(fold_rmse)
        mae_scores.append(fold_mae)
        print(f"     Fold {fold} | R2: {fold_r2:.4f}, RMSE: {fold_rmse:.4f}")
        fold += 1
        
    print(f"\n[CV 结果] 5折交叉验证平均 R2:   {np.mean(r2_scores):.4f} (±{np.std(r2_scores):.4f})")
    print(f"[CV 结果] 5折交叉验证平均 RMSE: {np.mean(rmse_scores):.4f}")
    
    # 交叉验证跑完后，用 100% 的数据训练最终版本模型以供保存生产部署
    print(f"  -> 正在用 100% 的数据训练最终实体模型...\n")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42)
    rf_model.fit(X, y)
 
    joblib.dump(rf_model, model_save_path)

    # 交叉验证下，整个数据集其实都已经历了一次无作弊的“测试”，所以评价指标直接取五折平均
    metrics = {
        "Cross_Validation_Results": { 
            "RMSE": float(np.mean(rmse_scores)), 
            "MAE": float(np.mean(mae_scores)), 
            "R2": float(np.mean(r2_scores)),
            "R2_std": float(np.std(r2_scores))
        }
    }

    with open(metrics_save_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)

    # 为了作图提取 100% 的这颗最终树的特征
    feature_importances = rf_model.feature_importances_
    importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': feature_importances}).sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(20)
    plt.barh(top_features['Feature'][::-1], top_features['Importance'][::-1], color='steelblue')
    plt.xlabel('Feature Importance')
    plt.title(f'Top 20 Features for {target_col}')
    plt.tight_layout()
    plt.savefig(fig_save_path, dpi=300)
    plt.close()

    # 将无作弊的 OOF（Out-of-Fold）跨折预测拼接进去
    df['pred_' + target_col] = oof_predictions
    # K-Fold模式下，对于 OOF 预测结果而言，所有数据都是“测试集”
    df['is_test_set'] = True

    out_cols = [target_col, 'pred_' + target_col, 'is_test_set']
    for c in ['site', 'date', 'date_only', 'month', 'year', 'season', 'T_24', 'T_4', 'T_mn', 'T_max_24', 'T_min_24']:
        if c in df.columns:
            out_cols.append(c)

    pred_save_path = os.path.join(pred_dir, f"rf_predictions_{target_col}.csv")
    df[out_cols].to_csv(pred_save_path, index=False, encoding='utf-8-sig')


def main():
    script_name = "06_tree_model"
    # 利用 config 动态路径，自动寻址训练数据
    data_path = os.path.join(LATEST_TRAIN_DATA_DIR, "rf_pretrain_data.csv")
    
    if not os.path.exists(data_path):
        print(f"[Error] Cannot find training data: {data_path}")
        return

    # 读取 config.py 中的用户自定义版号，并生成本次专属输出目录
    run_output_dir = get_script_output_dir(script_name)

    print(f"当前使用的训练集来源: {data_path}")
    print(f"本次树模型的输出产物基准目录为: {run_output_dir}")

    df = pd.read_csv(data_path)
    for target_col in ['e_4', 'e_mn']:
        if target_col in df.columns:
            train_and_save_model(df.copy(), target_col, version, run_output_dir)

    # 模型运行完毕后，将结果同步为 latest 目录，提供给 03 等下游作图
    refresh_latest_shortcuts(run_output_dir, RF_OUTPUT_DIR, script_name)

if __name__ == "__main__":
    main()
