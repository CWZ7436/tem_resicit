import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from config import LATEST_PREDICTION_DIR, LATEST_TRAIN_DATA_DIR, get_script_output_dir
from output_utils import refresh_latest_shortcuts

def main():
    script_name = "07_plot_box_whisker"
    output_dir = get_script_output_dir(script_name)
    
    # 1. Load predictions
    pred_path = os.path.join(LATEST_PREDICTION_DIR, "rf_predictions_e_4.csv")
    train_path = os.path.join(LATEST_TRAIN_DATA_DIR, "rf_train_data_e_4.csv")
    if not os.path.exists(pred_path):
        print(f"[Error] missing pred file: {pred_path}")
        return
        
    print(f"Loading data: {pred_path}")
    df = pd.read_csv(pred_path)
    
    # 2. Get temporal attributes
    # The generated rf_predictions_e_4.csv doesn't contain 'date' 
    # but the original rf_train_data_e_4.csv retains 'month'
    # We align 'month' from it because '06_tree_model' uses predicting on the same un-shuffled dataframe
    try:
        df_train = pd.read_csv(train_path, usecols=['month'])
        df['month'] = df_train['month']
    except Exception as e:
        print(f"Warning: Could not grab 'month' from train data. Using fallback...")
        
    df['Original_Error'] = df['T_4'] - df['T_24']
    df['Corrected_T_4'] = df['T_4'] - df['pred_e_4']
    df['Corrected_Error'] = df['Corrected_T_4'] - df['T_24']
    
    # 构造绘图所需的格式 (Melting)
    plot_df = pd.melt(df, 
                      id_vars=['month'], 
                      value_vars=['Original_Error', 'Corrected_Error'],
                      var_name='Error_Type', 
                      value_name='Error_Value')
    
    # 4. 绘制随时间(这里以月份为例)分布的箱线图
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='month', y='Error_Value', hue='Error_Type', data=plot_df, showfliers=False, palette="Set2")
    
    plt.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    plt.title('Original vs Corrected T_4 Error Over Time (by Month)', fontsize=16)
    plt.xlabel('Month', fontsize=14)
    plt.ylabel('Error (℃)', fontsize=14)
    plt.legend(title='Error Type')
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    
    fig_save_path = os.path.join(output_dir, "box_whisker_error_by_month.png")
    plt.savefig(fig_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[Success] 误差对比箱线图已保存至: {fig_save_path}")
    
    # 5. 绘制绝对温度 (T_4, Corrected_T_4, T_24) 随时间分布的箱线图
    plot_df_abs = pd.melt(df, 
                          id_vars=['month'], 
                          value_vars=['T_4', 'Corrected_T_4', 'T_24'],
                          var_name='Temp_Type', 
                          value_name='Temperature')
    
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='month', y='Temperature', hue='Temp_Type', data=plot_df_abs, showfliers=False, palette="Set1")
    
    plt.title('Absolute Temperature Comparison Over Time (by Month)', fontsize=16)
    plt.xlabel('Month', fontsize=14)
    plt.ylabel('Temperature (℃)', fontsize=14)
    plt.legend(title='Temperature Type')
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    
    fig_save_path_abs = os.path.join(output_dir, "box_whisker_abs_temp_by_month.png")
    plt.savefig(fig_save_path_abs, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[Success] 绝对温度对比箱线图已保存至: {fig_save_path_abs}")
    
    # 6. 更新 latest 快捷方式
    refresh_latest_shortcuts(output_dir, output_dir.parent.parent, script_name)

if __name__ == "__main__":
    main()

