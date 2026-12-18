# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=90)
b=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date>='2019-06-01' and data_version='v1'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c)
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio from shareholder_action where announce_date>='2020-01-01' and direction='增持'",c)
rp=pd.read_sql_query("select stock_code symbol,name,latest_announce announce_date,plan_amount_low,plan_amount_high,progress from repurchase where latest_announce>='2020-01-01'",c)
fc=pd.read_sql_query("select symbol,announce_date,forecast_type,change_pct_min,change_pct_max from forecast_event_new where announce_date>='2020-01-01'",c)
c.close()
b['trade_date']=pd.to_datetime(b['trade_date']); b=b.sort_values(['symbol','trade_date']); g=b.groupby('symbol',sort=False)
b['next_open']=g['open'].shift(-1); b['next_limit_up']=g['limit_up'].shift(-1)
dates=pd.DatetimeIndex(sorted(b.trade_date.unique())); NO=b.pivot(index='trade_date',columns='symbol',values='next_open'); C=b.pivot(index='trade_date',columns='symbol',values='close'); NL=b.pivot(index='trade_date',columns='symbol',values='next_limit_up')
mkt=C.pct_change().mean(axis=1)
# 增持
sh['announce_date']=pd.to_datetime(sh['announce_date']); sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(ratio=('ratio','sum')); sh=sh[sh.ratio>=0.02]; sh['type']='增持'; sh['strength']=sh.ratio
# 回购
rp['announce_date']=pd.to_datetime(rp['announce_date']); rp=rp[rp.progress.isin(['完成实施','实施中','董事会预案','股东大会通过'])]; rp=rp.groupby(['symbol','announce_date'],as_index=False).agg(plan=('plan_amount_high','max')); rp['type']='回购'; rp['strength']=rp.plan.fillna(0)
# 业绩预增
fc['announce_date']=pd.to_datetime(fc['announce_date']); fc=fc[fc.forecast_type.isin(['预增','略增','扭亏','续盈'])]; fc=fc.groupby(['symbol','announce_date'],as_index=False).agg(chg=('change_pct_min','max')); fc['type']='业绩正'; fc['strength']=fc.chg.fillna(0)
def prep(df,strength):
 df=df.merge(inst[['symbol','name','is_st']],on='symbol',how='left'); df['is_st']=(df.name.fillna('').str.contains('ST'))|(df.is_st.fillna(0)==1); df=df[~df.is_st]
 df['i']=np.searchsorted(dates,df.announce_date,side='left'); df=df[df.i+22<len(dates)].copy(); df['i']=df.i.astype(int); return df
sh=prep(sh,'ratio'); rp=prep(rp,'plan'); fc=prep(fc,'chg')
all_ev=pd.concat([sh[['symbol','announce_date','i','type','strength']],rp[['symbol','announce_date','i','type','strength']],fc[['symbol','announce_date','i','type','strength']]],ignore_index=True)
def calc(ev):
 rows=[]
 for _,r in ev.iterrows():
  i=r.i; s=r.symbol
  if s not in NO.columns: continue
  a=NO[s].iloc[i]; lim=NL[s].iloc[i]
  if pd.isna(a) or pd.isna(lim) or a<=0 or a>=lim*0.995: continue
  ex=C[s].iloc[i+21]
  if pd.isna(ex): continue
  rows.append((r.type,pd.Timestamp(dates[i]).year, ex/a-1-0.003))
 return pd.DataFrame(rows,columns=['type','year','ret'])
for name,df in [('增持',sh),('回购',rp),('业绩正',fc),('全部',all_ev)]:
 d=calc(df); print('\n===',name,len(d),'mean %.2f%%'%(d.ret.mean()*100)); print(d.groupby('year').ret.agg(['count','mean']).assign(mean=lambda x:x['mean']*100).round(2).to_string())
