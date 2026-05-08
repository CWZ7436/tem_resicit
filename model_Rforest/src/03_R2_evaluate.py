import pandas as pd
import os
import glob
from datetime import datetime
from sklearn.metrics import r2_score
import joblib
from output_utils import refresh_latest_shortcuts
from config import *

# 1.路径配置
data_dir = LATEST_TRAIN_DATA_DIR
pre_data_dir = LATEST_PREDICTION_DIR
script_name = "03_R2_evaluate"
results_dir = get_script_output_dir(script_name)
print(f"本次输出目录: {results_dir}")
# 2. 训练数据

def data_read(data_path):
    print("正在读取数据...")
    df = pd.read_csv(data_path)
    # print(f"数据读取完成，样本数量: {len(df)}")
    # print(f"数据包含的列: {df.columns.tolist()}")
    # print(f"数据预览:\n{df.head()}")
    # print(f"数据描述统计:\n{df.describe()}")
    # print(f"数据列的数量: {len(df.columns)}")
    print("数据读取完成。")
    return df

# df = data_read(os.path.join(data_dir, "rf_train_data.csv"))
# 3. 读取模型参数


def load_model(model_path):
    print(f"正在加载模型参数: {model_path}")
    model = joblib.load(model_path)
    params = model.get_params()
    print(f"模型参数加载完成: {params}")
    return model, params

def get_model_path(target_col):
    model_path = LATEST_TREE_MODELS_DIR / "models" / f"rf_model_{target_col}.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到 {target_col} 的模型文件: {model_path}")
    return model_path


def build_feature_matrix(df, model):
    drop_cols = ['site', 'date', 'e_4', 'e_mn', 'T_24', 'T_4', 'T_mn', 'season', 'year', 'month']
    x = df.drop(columns=drop_cols, errors='ignore')
    x = x.replace([pd.NA, pd.NaT, float('inf'), float('-inf')], 0).fillna(0)
    if not hasattr(model, 'feature_names_in_'):
        raise ValueError("警告: 当前模型没有 'feature_names_in_' 属性，无法做列名对齐。请确保使用的模型是基于 scikit-learn 训练的，并且在训练时没有进行过特征选择或列名修改。")
    
    # # if hasattr(model, 'feature_names_in_'):
    # #     train_cols = list(model.feature_names_in_)
    # #     now_cols = x.columns.tolist()
    # #     # 检查训练时的特征与当前数据的特征是否匹配
    # #     missing_cols = [col for col in train_cols if col not in now_cols] 
    # #     extra_cols = [col for col in now_cols if col not in train_cols]
    
    # if missing_cols:
    #     print(f"缺失的特征列: {missing_cols}")
    
    # print(f"多余特征列数量：{len(extra_cols)}")
    # if extra_cols:
    #     print(f"多余的特征列: {extra_cols}")
    train_cols = list(model.feature_names_in_)
    x = x.reindex(columns=train_cols, fill_value=0)
    return x


def predict_one_target(df, target_col):
    model_path = get_model_path(target_col)
    model, params = load_model(model_path)

    X = build_feature_matrix(df, model)
    
    if hasattr(model, 'feature_importances_') and hasattr(model, 'feature_names_in_'):
        importances = model.feature_importances_
        feature_names = model.feature_names_in_
        imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        imp_df = imp_df.sort_values(by='Importance', ascending=False)
        print(f"\n=======================================================")
        print(f"            {target_col} 模型特征重要度排行榜 (TOP 20)           ")
        print(f"=======================================================")
        print(imp_df.head(40).to_string(index=False))
        print(f"=======================================================\n")

    y_pred = model.predict(X)

    pred_col = f"{target_col}_pred"
    df[pred_col] = y_pred

    return df, model, params

if __name__ == "__main__":
    data_path = os.path.join(data_dir, "rf_pretrain_data.csv")
    df = data_read(data_path)
    for target in ['e_4', 'e_mn']:
        df, model, params = predict_one_target(df, target)

    if 'e_4_pred' in df.columns and 'e_4' in df.columns:
        r2_e4 = r2_score(df['e_4'], df['e_4_pred'])
        print(f"R² for e_4: {r2_e4:.4f}")

    if 'e_mn_pred' in df.columns and 'e_mn' in df.columns:
        r2_eMN = r2_score(df['e_mn'], df['e_mn_pred'])
        print(f"R² for e_mn: {r2_eMN:.4f}")

    out_path = os.path.join(results_dir, "predictions_with_r2.csv")
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"预测结果已保存至: {out_path}")

    refresh_latest_shortcuts(results_dir, RF_OUTPUT_DIR, script_name)
