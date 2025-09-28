import pandas as pd
import numpy as np
from datetime import datetime,timedelta

path = "data/onlineRetail.csv"

# dtype = {
#     'InvoiceNo':str,
#     'StockCode':str,
#     'Description':str,
#     'Quantity':int,
#     'InvoiceDate':object,
#     'UnitPrice':float,
#     'CustomerID':float,
#     'Country':object
# }

# df = pd.read_csv(path,dtype = dtype,encoding='utf-8')
df = pd.read_csv(path,encoding='utf-8')

# 参考
# https://qiita.com/Tadataka_Takahashi/items/18c4cd5aff82c67c9525

def mem_usage(pandas_obj):
    if isinstance(pandas_obj,pd.DataFrame):
        usage_b = pandas_obj.memory_usage(deep=True).sum()
    else:
        usage_b = pandas_obj.memory_usage(deep=True)
    usage_mb = usage_b /1024**2
    return "{:03.2f}MB".format(usage_mb)

# ランダムな日付を生成する関数
def random_dates(start,end,n):
    start_u = start.value//10**9
    end_u = end.value//10**9
    return pd.to_datetime(np.random.randint(start_u,end_u),unit='s')


# サイズを設定
size = 1000000

# データフレームの作成
df = pd.DataFrame({
    'A': np.random.choice(['foo', 'bar', 'baz'], size=size),
    'B': np.random.randint(0, 100, size=size),
    'C': np.random.rand(size),
    'D': random_dates(pd.to_datetime('2020-01-01'), pd.to_datetime('2023-12-31'), size)
})


print(f"Original DateFrame Memory usage:{mem_usage(df)}")

# 型の最適化 downcastでより小さい型に変換
df['A'] = df['A'].astype('category')
df['B'] = pd.to_numeric(df['B'],downcast='integer')
df['C'] = pd.to_numeric(df['C'],downcast='float')

print(f"Optimized DateFrame Memory usage:{mem_usage(df)}")

# カテゴリカル型の他のorderedパラメータの活用
df['A'] = pd.Categorical(df['A'],categories=['foo','bar','baz'],ordered=True)

# 日付型の期間指定による最適化
df['D'] = df['D'].astype(pd.PeriodDtype(freq='D'))


print(f"Further Optimized DateFrame Memory usage:{mem_usage(df)}")

# 高度なグループ操作
# データフレームの構造確認
print(df.columns)
print(df.head())

# カスタム集計関数の使用
def custom_agg(x):
    return pd.Series({
        'mean':x.mean(),
        'median':x.median(),
        'std':x.std(),
        'iqr':x.quantile(0.75)-x.quantile(0.25)
    })


result_custom = df.groupby('A')['C'].apply(custom_agg)
print(f"\nカスタム集計結果:{result_custom}")

# 複数列に対する異なる集計

# カテゴリカル列を使用した操作
# メモリ効率の良いイテレーション
# 効率の良いマージ
# 並列処理とdask