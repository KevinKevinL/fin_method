import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

# ==========================================
# 1. 环境配置与代理设置 (最新修正版)
# ==========================================
proxy_url = 'http://127.0.0.1:7890' 

# 说明：新版 yfinance 使用 curl_cffi，会拒绝 requests.Session
# 这里不再传 session，仅使用环境变量代理
os.environ['HTTP_PROXY'] = proxy_url
os.environ['HTTPS_PROXY'] = proxy_url

# ==========================================
# 2. 配置参数
# ==========================================
tickers = {
    'Risky_Crypto': ['BTC-USD', 'ETH-USD'],
    'Equity_Growth': ['QQQ', 'SPY'],
    'Safe_Hedge': ['GLD', 'TLT']
}

start_date = '2018-01-01'
end_date = '2024-12-31'
all_tickers = [item for sublist in tickers.values() for item in sublist]

print(f"🚀 开始任务：准备下载 {len(all_tickers)} 个资产的数据...")

# ==========================================
# 3. 数据下载模块 (适配新版 Session)
# ==========================================
data_dict = {}

def extract_close_series(df: pd.DataFrame):
    if df is None or df.empty:
        return None

    # MultiIndex 列优先处理
    if isinstance(df.columns, pd.MultiIndex):
        last_level = df.columns.get_level_values(-1)
        if 'Close' in last_level:
            s = df.xs('Close', axis=1, level=-1)
            return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
        if 'Adj Close' in last_level:
            s = df.xs('Adj Close', axis=1, level=-1)
            return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
        first_level = df.columns.get_level_values(0)
        if 'Close' in first_level:
            s = df.xs('Close', axis=1, level=0)
            return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
        if 'Adj Close' in first_level:
            s = df.xs('Adj Close', axis=1, level=0)
            return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    else:
        for name in ['Close', 'Adj Close', 'close', 'adj close']:
            if name in df.columns:
                return df[name]
        if df.shape[1] == 1:
            return df.iloc[:, 0]

    return None

for i, ticker in enumerate(all_tickers, 1):
    print(f"[{i}/{len(all_tickers)}] 正在获取 {ticker}...")
    
    success = False
    for attempt in range(3):
        try:
            df_raw = yf.download(
                ticker, 
                start=start_date, 
                end=end_date, 
                progress=False, 
                auto_adjust=True
            )
            
            if not df_raw.empty:
                s = extract_close_series(df_raw)
                if s is not None:
                    data_dict[ticker] = s
                    print(f"  ✅ {ticker} 下载成功")
                    success = True
                    break
                else:
                    print(f"  ⚠️ {ticker} 第 {attempt+1} 次尝试：未找到 Close/Adj Close 列，列名={list(df_raw.columns)}")
            else:
                print(f"  ⚠️ {ticker} 第 {attempt+1} 次尝试：数据为空")
                
        except Exception as e:
            print(f"  ❌ {ticker} 第 {attempt+1} 次报错: {e}")
            time.sleep(2)
        
    if i < len(all_tickers):
        time.sleep(1) # 稍微降低频率

# ==========================================
# 4. 数据清洗与对齐
# ==========================================
if data_dict:
    data = pd.DataFrame(data_dict)
    
    # 统一去掉时区，防止合并冲突
    data.index = data.index.tz_localize(None)
    
    # 清洗：先填充周末（ffill），再剔除开头的空值
    data = data.ffill().dropna()
    
    print("\n📊 数据预览:")
    print(data.head())
    
    data.to_csv('project_market_data.csv')
    print(f"\n💾 数据已保存至: project_market_data.csv")
else:
    print("‼️ 错误：未能下载任何数据，请确认你的 7890 代理端口是否开启。")
    exit()

# ==========================================
# 5. 可视化
# ==========================================
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('ggplot')

# 归一化价格走势
normalized_data = (data / data.iloc[0]) * 100
plt.figure(figsize=(12, 6))
for col in normalized_data.columns:
    plt.plot(normalized_data.index, normalized_data[col], label=col)

plt.title('Normalized Asset Performance (Base=100)')
plt.legend()
plt.show()

# 相关性热力图
plt.figure(figsize=(10, 8))
sns.heatmap(data.pct_change().corr(), annot=True, cmap='RdYlGn', center=0)
plt.title('Asset Correlation Matrix')
plt.show()