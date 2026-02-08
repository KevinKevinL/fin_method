import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ==========================================
# 1. 数据读取与对齐
# ==========================================
print("正在读取数据...")
try:
    # 读取之前步骤生成的CSV文件
    df_pred = pd.read_csv('prediction_results.csv', index_col=0, parse_dates=True)
    df_market = pd.read_csv('project_market_data.csv', index_col=0, parse_dates=True)
except FileNotFoundError:
    print("错误：找不到数据文件。请确保先运行了前两阶段的代码（下载数据+预测）。")
    exit()

# 对齐日期索引：确保预测和市场数据的时间轴完全一致
common_index = df_pred.index.intersection(df_market.index)
df_pred = df_pred.loc[common_index]
df_market = df_market.loc[common_index]

# 设定资产池
# 风险资产: BTC (模拟杠杆交易的基础)
# 安全资产: QQQ (纳斯达克ETF，作为底仓)
risky_returns = df_market['BTC-USD'].pct_change().loc[common_index]
safe_returns = df_market['QQQ'].pct_change().loc[common_index]

# ==========================================
# 2. 核心参数设置 (Lecture 2 & 4)
# ==========================================
# GAMMA: 鲁棒性参数 (针对预测误差的厌恶程度)
# 调低至 0.6，让模型更"勇敢"，敢于在预测信号较强时入场
GAMMA = 0.2

# LAMBDA: 风险厌恶系数 (针对组合总波动的厌恶程度)
# 2.0 是典型的风险厌恶系数
LAMBDA = 0.5

# 计算动态 Sigma (恐慌指数)
# 使用过去21天(1个月)的预测残差标准差
df_pred['Rolling_Sigma'] = (df_pred['Actual_Return'] - df_pred['Pred_Return']).rolling(21).std()
# 填充初期空值
df_pred['Rolling_Sigma'] = df_pred['Rolling_Sigma'].fillna(df_pred['Rolling_Sigma'].mean())

print(f"参数设置: Gamma={GAMMA}, Lambda={LAMBDA}")
print(f"当前市场平均预测误差 (Sigma): {df_pred['Rolling_Sigma'].mean():.4f}")

# ==========================================
# 3. 定义修正后的鲁棒优化目标函数
# ==========================================
def robust_mean_variance_utility(weights, mu_risky, sigma_risky, mu_safe, sigma_safe, cov_matrix):
    w_r, w_s = weights
    
    # --- A. 鲁棒收益调整 (Robust Mean Adjustment) ---
    # 我们只信任"下界"收益。
    # 如果预测误差 (sigma_risky) 很大，mu_risky 就会被大幅扣减
    mu_risky_robust = mu_risky - (GAMMA * sigma_risky)
    
    # 安全资产相对稳定，惩罚较小
    mu_safe_robust = mu_safe - (0.5 * sigma_safe)
    
    # 1. 计算组合的鲁棒预期收益
    port_return = w_r * mu_risky_robust + w_s * mu_safe_robust
    
    # 2. 计算组合的方差
    port_var = np.dot(weights.T, np.dot(cov_matrix, weights))
    
    # --- B. 均值-方差效用函数 (Mean-Variance Utility) ---
    # Utility = E[r] - 0.5 * Lambda * Variance
    utility = port_return - 0.5 * LAMBDA * port_var
    
    # 因为 minimize 求最小值，所以返回负效用
    return -utility

# ==========================================
# 4. 滚动回测 (Rolling Backtest Engine)
# ==========================================
portfolio_returns = []
weights_history = []
dates = []

print("开始执行动态资产配置回测...")

for t in range(len(df_pred)):
    # 1. 获取当日市场状态
    mu_forecast = df_pred['Pred_Return'].iloc[t]   # 模型预测明天的收益
    current_sigma = df_pred['Rolling_Sigma'].iloc[t] # 当前预测的不确定性
    
    # 2. 获取股票的历史参数 (过去60天)
    recent_safe = safe_returns.iloc[max(0, t-60):t+1]
    if len(recent_safe) < 10: 
        # 初期数据不足时，默认持仓
        portfolio_returns.append(0)
        weights_history.append([0, 1])
        dates.append(df_pred.index[t])
        continue
        
    mu_safe_hist = recent_safe.mean()
    sigma_safe_hist = recent_safe.std()
    
    # 3. 构造协方差矩阵
    # 假设相关性 rho = 0.3 (币股弱正相关)
    rho = 0.3
    cov_val = rho * current_sigma * sigma_safe_hist
    cov_matrix = np.array([
        [current_sigma**2, cov_val],
        [cov_val, sigma_safe_hist**2]
    ])
    
    # 4. 优化求解
    # 约束：权重之和为1，不做空 (0 <= w <= 1)
    cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bnds = ((0, 1.0), (0, 1.0)) 
    init_guess = [0.2, 0.8] 
    
    res = minimize(robust_mean_variance_utility, init_guess, 
                   args=(mu_forecast, current_sigma, mu_safe_hist, sigma_safe_hist, cov_matrix),
                   method='SLSQP', bounds=bnds, constraints=cons)
    
    # 5. 记录与执行
    w_opt = res.x
    weights_history.append(w_opt)
    dates.append(df_pred.index[t])
    
    # 计算次日真实收益
    # 注意：这里逻辑上是用 T 日收盘后的决定，去吃 T+1 日的收益
    real_ret_risky = risky_returns.iloc[t]
    real_ret_safe = safe_returns.iloc[t]
    
    port_ret = w_opt[0] * real_ret_risky + w_opt[1] * real_ret_safe
    portfolio_returns.append(port_ret)

# ==========================================
# 5. 结果可视化
# ==========================================
df_res = pd.DataFrame(index=dates)
df_res['Strategy_Return'] = portfolio_returns
df_res['Crypto_Weight'] = [w[0] for w in weights_history]

# 计算累计净值
df_res['Cum_Strategy'] = (1 + df_res['Strategy_Return']).cumprod()
df_res['Cum_Crypto'] = (1 + risky_returns.loc[dates]).cumprod()
df_res['Cum_Stock'] = (1 + safe_returns.loc[dates]).cumprod()

# --- 图表 1: 净值走势 (Proof of Profit) ---
plt.figure(figsize=(12, 6))
plt.plot(df_res.index, df_res['Cum_Strategy'], label='Robust Strategy (Dynamic)', color='#1f77b4', linewidth=2)
plt.plot(df_res.index, df_res['Cum_Stock'], label='Stock Benchmark (QQQ)', color='green', linestyle='--')
plt.plot(df_res.index, df_res['Cum_Crypto'], label='Crypto Benchmark (BTC)', color='gray', alpha=0.3)

plt.title('Robust Strategy Performance (Mean-Variance Utility)', fontsize=14)
plt.ylabel('Cumulative Return', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- 图表 2: 动态仓位机制 (Proof of Logic) ---
fig, ax1 = plt.subplots(figsize=(12, 5))

color = 'tab:blue'
ax1.set_xlabel('Date')
ax1.set_ylabel('Crypto Weight (%)', color=color, fontsize=12)
ax1.fill_between(df_res.index, 0, df_res['Crypto_Weight'], color=color, alpha=0.4, label='Crypto Allocation')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_ylim(-0.05, 1.05)

ax2 = ax1.twinx() 
color = 'tab:red'
ax2.set_ylabel('Prediction Uncertainty (Sigma)', color=color, fontsize=12)
ax2.plot(df_pred.loc[dates].index, df_pred.loc[dates]['Rolling_Sigma'], color=color, linestyle='--', linewidth=1, label='Uncertainty (Sigma)')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Dynamic Allocation Mechanism: Weights vs. Uncertainty', fontsize=14)
plt.show()

# --- 输出最终指标 ---
total_ret = df_res['Cum_Strategy'].iloc[-1] - 1
ann_ret = df_res['Strategy_Return'].mean() * 252
ann_vol = df_res['Strategy_Return'].std() * np.sqrt(252)
sharpe = (ann_ret - 0.02) / ann_vol
max_dd = (df_res['Cum_Strategy'] / df_res['Cum_Strategy'].cummax() - 1).min()

print("-" * 30)
print(f"策略最终指标:")
print(f"总收益 (Total Return): {total_ret*100:.2f}%")
print(f"年化收益 (Ann Return): {ann_ret*100:.2f}%")
print(f"夏普比率 (Sharpe Ratio): {sharpe:.2f}")
print(f"最大回撤 (Max Drawdown): {max_dd*100:.2f}%")
print("-" * 30)