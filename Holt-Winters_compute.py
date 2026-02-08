import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

# ==========================================
# 1. 数据预处理
# ==========================================
# 读取之前保存的数据
df = pd.read_csv('project_market_data.csv', index_col=0, parse_dates=True)

# 计算对数收益率 (Log Returns) -这是建模的标准做法
# Log Return = ln(Pt / Pt-1)
log_returns = np.log(df / df.shift(1)).dropna()

# 选取 BTC 作为我们的"高风险杠杆资产"进行预测
target_asset = 'BTC-USD'
series = log_returns[target_asset]

# ==========================================
# 2. 设置滚动回测参数
# ==========================================
window_size = 252       # 训练窗口：使用过去 252 天（约1年）的数据来训练模型
test_start_index = window_size
n_steps = len(series) - test_start_index

print(f"开始滚动预测...")
print(f"总样本数: {len(series)}, 测试集长度: {n_steps} 天")
print("这可能需要几分钟，请耐心等待...")

# 存储结果的列表
predictions = []
history = list(series.iloc[:window_size]) # 初始化训练集
confidence_intervals = [] # 存储预测的不确定性 (Sigma)

# ==========================================
# 3. 核心循环：滚动预测 (Rolling Forecast)
# ==========================================
# 模拟：每天收盘后，用过去的数据训练模型，预测明天
for t in range(n_steps):
    # 1. 获取当前训练窗口数据
    train_data = history[-window_size:] 
    
    # 2. 构建 Holt-Winters 模型 (Lecture 3)
    # trend='add' 表示捕捉加性趋势，damped=True 防止趋势过度外推
    try:
        model = ExponentialSmoothing(
            train_data, 
            trend='add', 
            damped_trend=True, 
            seasonal=None
        ).fit(optimized=True)
        
        # 3. 预测下一天 (t+1)
        forecast = model.forecast(1).iloc[0]
        
        # 4. 关键步骤：计算模型的不确定性 (Prediction Error / Sigma)
        # 我们用模型在训练集上的残差标准差，来代表"当前的预测风险"
        # 这就是 Lecture 4 鲁棒优化的核心输入参数 delta
        residuals = model.resid
        sigma = residuals.std()
        
    except:
        # 如果模型报错（极少数情况），用简单移动平均代替
        forecast = np.mean(train_data)
        sigma = np.std(train_data)

    predictions.append(forecast)
    confidence_intervals.append(sigma)
    
    # 5. 将真实的今天数据加入历史，用于明天的预测
    actual_value = series.iloc[test_start_index + t]
    history.append(actual_value)
    
    # 打印进度条
    if (t + 1) % 100 == 0:
        print(f"已完成 {t + 1} / {n_steps} 天的预测")

# ==========================================
# 4. 整理结果与可视化
# ==========================================
# 创建结果 DataFrame
results_df = pd.DataFrame(index=series.index[test_start_index:])
results_df['Actual_Return'] = series.iloc[test_start_index:]
results_df['Pred_Return'] = predictions
results_df['Sigma_Error'] = confidence_intervals # 这是鲁棒优化的"不确定性半径"

# 这是一个简单的交易信号演示 (Lecture 3)
# 预测涨且 > 0 -> 信号 1，否则 -1 (仅供观察，不用作最终策略，最终策略用 Lecture 4 优化)
results_df['Direction_Correct'] = np.sign(results_df['Pred_Return']) == np.sign(results_df['Actual_Return'])

print("\n预测完成！")
print(f"方向预测准确率: {results_df['Direction_Correct'].mean() * 100:.2f}%")

# 可视化：预测值 vs 真实值 (取最后100天展示，太长看不清)
plt.figure(figsize=(12, 6))
subset = results_df.iloc[-100:]

plt.plot(subset.index, subset['Actual_Return'], label='Actual Returns', alpha=0.4, color='gray')
plt.plot(subset.index, subset['Pred_Return'], label='Holt-Winters Forecast', color='red', linewidth=1.5)

# 画出 95% 置信区间 (2倍标准差) - 这里的宽度就是"不确定性集合"的大小
plt.fill_between(subset.index, 
                 subset['Pred_Return'] - 1.96 * subset['Sigma_Error'], 
                 subset['Pred_Return'] + 1.96 * subset['Sigma_Error'], 
                 color='red', alpha=0.1, label='95% Prediction Interval')

plt.title(f'{target_asset} Return Forecast with Uncertainty Bands (Last 100 Days)', fontsize=14)
plt.legend()
plt.show()

# 保存这一步的结果，给下一步优化使用
results_df.to_csv('prediction_results.csv')
print("预测结果已保存为 'prediction_results.csv'")