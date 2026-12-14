# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,lightgbm as lgb
from sklearn.metrics import mean_squared_error
DB=r'E:\aiq-portable\data\aiq.db'; c=sqlite3.connect(DB,timeout=60)
df=pd.read_sql_query("select symbol,trade_date,open,high,low,close,volume,amount,limit_up,suspended from daily_bar where trade_date between '2023-06-01' and '2026-12-14' and data_version='v1'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c); c.close()
df['trade_date']=pd.to_datetime(df['trade_date']); df=df.sort_values(['symbol','trade_date']).reset_index(drop=True); g=df.groupby('symbol',sort=False)
# rolling features prior to T (shift 1)
df['prev_close']=g['close'].shift(1)
for w in [5,20]:
 df[f'ret_{w}']=g['close'].shift(1)/g['close'].shift(1+w)-1
 df[f'vol_{w}']=g['close'].pct_change().groupby(df['symbol']).transform(lambda s: s.shift(1).rolling(w).std())
df['vol_ratio']=g['volume'].shift(1)/g['volume'].shift(1).groupby(df['symbol']).transform(lambda s:s.rolling(20).mean())
df['amt_ma20']=g['amount'].shift(1).groupby(df['symbol']).transform(lambda s:s.rolling(20).mean())
# next days
for col,new,sh in [('open','next_open',-1),('close','next_close',-1),('limit_up','next_limit_up',-1),('close','next2_close',-2),('open','next2_open',-2)]:
 df[new]=g[col].shift(sh)
df=df.merge(inst,on='symbol',how='left'); df['is_st']=(df.name.fillna('').str.contains('ST'))|(df.is_st.fillna(0)==1)
df['lu']=(df.suspended.fillna(0)==0)&(df.limit_up.fillna(0)>0)&(df.close>=df.limit_up*0.995)
# streak
streak=np.zeros(len(df),dtype=np.int16); syms=df.symbol.to_numpy(); lu=df.lu.to_numpy(); cur=0
for i in range(len(df)):
 if i>0 and syms[i]==syms[i-1]: cur=cur+1 if lu[i] else 0
 else: cur=1 if lu[i] else 0
 streak[i]=cur
df['streak']=streak
df['board']=np.where(df.symbol.str.startswith(('300','301','688','689')),20,np.where(df.symbol.str.startswith(('920','8','4')),30,10))
# market
idx=pd.read_parquet(r'E:\西西弗斯\lab\out\648\idx_000300.parquet'); idx['trade_date']=pd.to_datetime(idx['trade_date']); idx=idx.sort_values('trade_date').set_index('trade_date'); idx['ma60']=idx['close'].rolling(60).mean(); idx['mkt_up']=(idx['close']>idx['ma60']).astype(int); idx['mkt_ret20']=idx['close'].pct_change(20)
df=df.merge(idx[['mkt_up','mkt_ret20']],left_on='trade_date',right_index=True,how='left')
# event set
ev=df[df.lu&(~df.is_st)].copy()
ev['lu_count']=ev.groupby('trade_date')['symbol'].transform('count')
ev['next_open_lu']=ev.next_open>=ev.next_limit_up*0.995
ev['gap']=ev.next_open/ev.close-1
ev['ret_target']=ev.next2_close/ev.next_open-1
ev['ret_t1']=ev.next_close/ev.next_open-1
ev['ret_t']=ev.close/ev.prev_close-1
ev['open_ret']=ev.open/ev.prev_close-1
ev['intraday']=ev.close/ev.open-1
ev['range']=(ev.high-ev.low)/ev.prev_close
ev['log_amt']=np.log(ev.amount.clip(lower=1))
ev['top20']=ev.close/ev.close.groupby(ev.symbol).transform(lambda s:s.rolling(20).max())-1
# median vol by board? no
# filter buyable: next open not limit-up, next open finite
ev=ev[(~ev.next_open_lu)&ev.next_open.notna()&ev.next2_close.notna()&(ev.next_open>0)].copy()
feats=['streak','board','ret_t','open_ret','intraday','range','ret_5','ret_20','vol_20','vol_ratio','log_amt','lu_count','mkt_up','mkt_ret20','gap']
ev=ev.dropna(subset=feats).copy()
ev['ym']=ev.trade_date.dt.strftime('%Y-%m')
print('events usable',len(ev),'by year',ev.trade_date.dt.year.value_counts().sort_index().to_dict())
# time split
train=ev[ev.trade_date<'2026-01-01'].copy(); test=ev[ev.trade_date>='2026-01-01'].copy()
print('train',len(train),'test',len(test))
model=lgb.LGBMRegressor(n_estimators=200,learning_rate=0.03,num_leaves=15,min_child_samples=100,subsample=0.8,colsample_bytree=0.8,random_state=42,verbose=-1)
model.fit(train[feats],train['ret_target'])
test['pred']=model.predict(test[feats])
def report(x,label):
 print('%-28s n=%5d mean %+6.3f%% win %4.1f%%'%(label,len(x),x.ret_target.mean()*100,(x.ret_target>0).mean()*100))
report(test,'all test')
report(test[test.board==20],'test board20')
for k in [1,2,3,5,10]:
 picks=test.sort_values(['trade_date','pred'],ascending=[True,False]).groupby('trade_date').head(k)
 report(picks,'top%d/day'%k)
# top quantile 10%
test['rank']=test.groupby('trade_date')['pred'].rank(pct=True)
report(test[test['rank']>=0.9],'top10% score')
# daily average portfolio return of top k (net 0.3%)
for k in [1,2,3,5]:
 picks=test.sort_values(['trade_date','pred'],ascending=[True,False]).groupby('trade_date').head(k)
 daily=picks.groupby('trade_date').ret_target.mean()-0.003
 print('top%d net daily avg %+6.3f%% days %d ann(approx) %+6.1f%%'%(k,daily.mean()*100,len(daily),daily.mean()*252*100))
print('feature importance'); print(pd.Series(model.feature_importances_,index=feats).sort_values(ascending=False).head(10).to_string())
