import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=60)
df=pd.read_sql_query("select symbol,trade_date,open,high,low,close,volume,amount,limit_up,suspended from daily_bar where trade_date between '2024-01-01' and '2026-12-14' and data_version='v1'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c); c.close()
df['trade_date']=pd.to_datetime(df['trade_date']); df=df.sort_values(['symbol','trade_date']).reset_index(drop=True); g=df.groupby('symbol',sort=False)
for col,new,sh in [('close','prev_close',1),('open','next_open',-1),('close','next_close',-1),('limit_up','next_limit_up',-1),('close','next2_close',-2)]: df[new]=g[col].shift(sh)
df=df.merge(inst,on='symbol',how='left'); df['is_st']=(df.name.fillna('').str.contains('ST'))|(df.is_st.fillna(0)==1)
df['lu']=(df.suspended.fillna(0)==0)&(df.limit_up.fillna(0)>0)&(df.close>=df.limit_up*0.995)
df['board']=np.where(df.symbol.str.startswith(('300','301','688','689')),20,np.where(df.symbol.str.startswith(('920','8','4')),30,10))
ev=df[df.lu&(~df.is_st)&df.next2_close.notna()].copy(); ev['gap']=ev.next_open/ev.close-1; ev['ret']=ev.next2_close/ev.next_open-1; ev['next_open_lu']=ev.next_open>=ev.next_limit_up*0.995
ev=ev[~ev.next_open_lu]
for b in [20,30]:
 x=ev[(ev.board==b)&(ev.gap>=0)&(ev.gap<0.1)]
 print('\nboard',b,'gap0-10 n',len(x),'mean %.2f%% win %.1f%%'%(x.ret.mean()*100,(x.ret>0).mean()*100))
 for y,g in x.groupby(x.trade_date.dt.year): print(' ',y,'n',len(g),'mean %.2f%% win %.1f%%'%(g.ret.mean()*100,(g.ret>0).mean()*100))
 for y in [2025,2026]:
  g=x[x.trade_date.dt.year==y].ret; print(' net',y,'%.2f%%'%((g.mean()-0.003)*100))
