# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,lightgbm as lgb
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=60)
pool=pd.read_sql_query("select * from limit_up_pool where trade_date between '2026-07-20' and '2026-12-14'",c)
bars=pd.read_sql_query("select symbol,trade_date,open,high,low,close,volume,amount,limit_up,suspended from daily_bar where trade_date between '2026-06-01' and '2026-12-14' and data_version='v1'",c)
c.close()
pool['trade_date']=pd.to_datetime(pool['trade_date']); bars['trade_date']=pd.to_datetime(bars['trade_date'])
bars=bars.sort_values(['symbol','trade_date']).reset_index(drop=True); g=bars.groupby('symbol',sort=False)
for col,new,sh in [('close','prev_close',1),('open','next_open',-1),('close','next_close',-1),('limit_up','next_limit_up',-1),('open','next2_open',-2),('close','next2_close',-2)]: bars[new]=g[col].shift(sh)
bars['blu']=(bars.suspended.fillna(0)==0)&(bars.limit_up.fillna(0)>0)&(bars.close>=bars.limit_up*0.995)
# limit-up streak in bars
streak=np.zeros(len(bars),dtype=np.int16); sy=bars.symbol.to_numpy(); lu=bars.blu.to_numpy(); cur=0
for i in range(len(bars)):
 if i>0 and sy[i]==sy[i-1]: cur=cur+1 if lu[i] else 0
 else: cur=1 if lu[i] else 0
 streak[i]=cur; bars['streak']=streak
bars=bars[['symbol','trade_date','prev_close','next_open','next_close','next_limit_up','next2_close','streak']]
ev=pool.merge(bars,on=['symbol','trade_date'],how='inner')
# time features
def hm(x):
 s=str(x).zfill(6); return int(s[:2])*60+int(s[2:4])+int(s[4:6])/60
ev['first_min']=ev.first_limit_time.map(hm); ev['last_min']=ev.last_limit_time.map(hm)
ev['stat_num']=ev.limit_stat.fillna('').str.split('/').str[0].astype(float)
ev['board']=np.where(ev.symbol.str.startswith(('300','301','688','689')),20,np.where(ev.symbol.str.startswith(('920','8','4')),30,10))
ev['gap']=ev.next_open/ev.latest_price-1
ev['next_open_lu']=ev.next_open>=ev.next_limit_up*0.995
ev['ret_target']=ev.next2_close/ev.next_open-1
ev['ret_t1']=ev.next_close/ev.next_open-1
# filter: is_zt=1, next open buyable, finite
ev=ev[(ev.is_zt==1)&(~ev.next_open_lu)&ev.next_open.notna()&ev.next2_close.notna()&(ev.next_open>0)].copy()
ev['log_flow']=np.log(ev.flow_amt.clip(lower=1))
ev['early']=(ev.first_min<=9*60+35).astype(int)
feats=['board','turnover_rate','first_min','last_min','open_times','log_flow','stat_num','early','gap','streak']
ev=ev.dropna(subset=feats).copy()
ev['ym']=ev.trade_date.dt.strftime('%Y-%m')
print('events',len(ev)); print(ev.ym.value_counts().sort_index().to_string())
train=ev[ev.trade_date<'2026-10-01'].copy(); test=ev[ev.trade_date>='2026-10-01'].copy()
print('train',len(train),'test',len(test))
m=lgb.LGBMRegressor(n_estimators=120,learning_rate=0.03,num_leaves=10,min_child_samples=40,subsample=0.8,colsample_bytree=0.8,random_state=42,verbose=-1)
m.fit(train[feats],train.ret_target)
test['pred']=m.predict(test[feats])
def rep(x,l): print('%-24s n=%4d mean %+6.3f%% win %4.1f%%'%(l,len(x),x.ret_target.mean()*100,(x.ret_target>0).mean()*100))
rep(test,'all test')
for k in [1,2,3,5,10]:
 p=test.sort_values(['trade_date','pred'],ascending=[True,False]).groupby('trade_date').head(k); rep(p,'top%d/day'%k)
test['rank']=test.groupby('trade_date').pred.rank(pct=True); rep(test[test['rank']>=.9],'top10%')
print('importance'); print(pd.Series(m.feature_importances_,index=feats).sort_values(ascending=False).to_string())
