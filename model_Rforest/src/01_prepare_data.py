import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from config import *

def main():
    print("="*50)
    print(" 模块 1: 数据加载与整理 (Random Forest规范化)")
    print("="*50)
    
    if not os.path.exists(INPUT_DATA_PATH):
        raise FileNotFoundError(f"找不到输入数据: {INPUT_DATA_PATH}")

    print(f"1. 正在读取预处理特征池: {INPUT_DATA_PATH}")
    df = pd.read_csv(INPUT_DATA_PATH)
    print(f"原始数据大小: {df.shape}")
    
    # 抽取目标 y 
    assert TARGET_COL in df.columns, f"目标列 {TARGET_COL} 不在数据中"
    y = df[TARGET_COL].copy()
    
    # 梳理剔除列表（仅剔除在 DataFrame 中真实存在的列）
    to_drop = [col for col in LEAKAGE_COLS if col in df.columns]
    X = df.drop(columns=to_drop)
    
    if 'site' in X.columns:
        print("2. 'site' 将保留在矩阵中，但在训练前会被隔离，此处保障它是 str/object 类型方便作为 groupby 键值...")
        X['site'] = X['site'].astype(str)
    
    print(f"参与后续筛选的特征矩阵维度: {X.shape}")
    
    print("3. 正在划分训练集与测试集 (8:2)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    out_train_x = os.path.join(DATA_DIR, "X_train.pkl")
    out_test_x = os.path.join(DATA_DIR, "X_test.pkl")
    out_train_y = os.path.join(DATA_DIR, "y_train.pkl")
    out_test_y = os.path.join(DATA_DIR, "y_test.pkl")
    
    print("4. 正在保存切分后的数据块...")
    with open(out_train_x, 'wb') as f: pickle.dump(X_train, f)
    with open(out_test_x, 'wb') as f: pickle.dump(X_test, f)
    with open(out_train_y, 'wb') as f: pickle.dump(y_train, f)
    with open(out_test_y, 'wb') as f: pickle.dump(y_test, f)
    
    print(f"数据准备完成! 文件已保存在: {DATA_DIR}")

if __name__ == "__main__":
    main()