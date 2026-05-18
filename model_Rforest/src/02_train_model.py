import os
import pickle
import joblib
from sklearn.ensemble import RandomForestRegressor
from config import *

def main():
    print("="*50)
    print(" 模块 2: Random Forest 正式模型训练")
    print("="*50)
    
    print("1. 正在加载经过降维筛选后的训练集数据...")
    with open(os.path.join(DATA_DIR, "X_train.pkl"), 'rb') as f:
        X_train = pickle.load(f)
    with open(os.path.join(DATA_DIR, "y_train.pkl"), 'rb') as f:
        y_train = pickle.load(f)
        
    # 强制将 site 列分离，确保不进入训练计算，但保存起来未来如果需要也能对齐索引
    if 'site' in X_train.columns:
        train_sites = X_train['site'].copy()
        X_train = X_train.drop(columns=['site'])
        print(f"已屏蔽 'site' 维度，纯模型输入特征维度: {X_train.shape}")
        
    print("2. 正在初始化 Random Forest 模型...")
    # 基于在 config.py 中配置的参数字典
    model = RandomForestRegressor(**RF_PARAMS)
    
    print(f"3. 开始训练模型 (数据量: {X_train.shape[0]} 行 x {X_train.shape[1]} 列)... 此过程可能较长")
    model.fit(X_train, y_train)
    
    print("4. 模型训练完毕，正在持久化保存...")
    model_path = os.path.join(MODEL_DIR, "rf_model.joblib")
    joblib.dump(model, model_path)
    
    print(f"模型成功保存至: {model_path}\n")

if __name__ == "__main__":
    main()