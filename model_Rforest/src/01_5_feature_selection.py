import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from config import *

def main():
    print("="*50)
    print(" 模块 1.5: Random Forest 预训练与全量特征筛选")
    print("="*50)
    
    print("1. 正在加载初始切分的数据集...")
    with open(os.path.join(DATA_DIR, "X_train.pkl"), 'rb') as f:
        X_train = pickle.load(f)
    with open(os.path.join(DATA_DIR, "y_train.pkl"), 'rb') as f:
        y_train = pickle.load(f)
        
    print(f"原始训练集数据形状: {X_train.shape}")
    
    # 强制剔除 'site'，确保它不参与预训练
    features = [col for col in X_train.columns if col != 'site']
    X_train_fs = X_train[features]
    
    print("2. 正在构建基准模型并进行全量特征预训练...")
    # 使用少量树(n_estimators=10)快速跑一遍算出每个特征分裂带来的评估
    fs_model = RandomForestRegressor(
        n_estimators=20,
        max_depth=6,
        random_state=42, 
        n_jobs=-1
    )
    fs_model.fit(X_train_fs, y_train)
    
    # 提取重要性
    df_imp = pd.DataFrame({
        'feature': features, 
        'importance': fs_model.feature_importances_
    }).sort_values(by='importance', ascending=False)
    
    # 筛选条件：凡是重要性 > 0 的特征予以保留
    selected_features = df_imp[df_imp['importance'] > 0]['feature'].tolist()
    dropped_features = df_imp[df_imp['importance'] <= 0]['feature'].tolist()
    
    print(f"\n3. 预训练特征筛选判定完成！")
    print(f"   [保留] {len(selected_features)} 个有效特征。")
    print(f"   [剔除] {len(dropped_features)} 个冗余/零重要性特征。")
    if dropped_features:
        print(f"   >> 被剔除的特征名单: {dropped_features}")
        
    # 把 site 列重新加回到保留名单列表里 (因为后续验证和画图需要依赖 site 原 gb 等)
    keep_cols = selected_features + (['site'] if 'site' in X_train.columns else [])
    
    print("\n4. 正在缩减特征矩阵维度并覆盖更新打包文件...")
    X_train_filtered = X_train[keep_cols]
    
    with open(os.path.join(DATA_DIR, "X_test.pkl"), 'rb') as f:
        X_test = pickle.load(f)
    X_test_filtered = X_test[keep_cols]
    
    with open(os.path.join(DATA_DIR, "X_train.pkl"), 'wb') as f:
        pickle.dump(X_train_filtered, f)
    with open(os.path.join(DATA_DIR, "X_test.pkl"), 'wb') as f:
        pickle.dump(X_test_filtered, f)
        
    # 根据特征重要性留出报表文件以供查阅
    df_imp.to_csv(os.path.join(OUTPUT_DIR, "pretrain_feature_importance.csv"), index=False)
    print(f"预训练特征重要性权重报表已保存: {os.path.join(OUTPUT_DIR, 'pretrain_feature_importance.csv')}\n")

if __name__ == "__main__":
    main()