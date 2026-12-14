import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=60)
bars=pd.read_sql_query("select symbol,trade_date,open,close,limit_up,suspended from daily_bar where trade_date>='2023-06-01' and data_version='v1'",c)
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio,price from shareholder_action where announce_date>='2024-01-01' and direction='增持'",c)
inst=pd.read_sql_query("select symbol,name,is_st,delist_date,status from instrument",c); c.close()
print('events on delisted', sh.merge(inst,on='symbol',how='left').query("delist_date.notna() or status!='active'").shape[0], 'of',len(sh))
sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum'),price=('price','mean'))
sh=sh.merge(inst,on='symbol',how='left'); sh['is_st']=(sh.name.fillna('').str.contains('ST'))|(sh.is_st.fillna(0)==1); sh=sh[~sh.is_st]
bars['trade_date']=pd.to_datetime(bars['trade_date']); bars=bars.sort_values(['symbol','trade_date']); g=bars.groupby('symbol',sort=False)
bars['next_open']=g['open'].shift(-1); bars['next_limit_up']=g['limit_up'].shift(-1); bars=bars.drop_duplicates(['symbol','trade_date'])
O=bars.pivot(index='trade_date',columns='symbol',values='open'); C=bars.pivot(index='trade_date',columns='symbol',values='close'); NL=bars.pivot(index='trade_date',columns='symbol',values='next_limit_up')
dates=O.index; dmap={d:i for i,d in enumerate(dates)}; sh['announce_date']=pd.to_datetime(sh['announce_date']); sh['i']=sh['announce_date'].map(dmap); sh=sh.dropna(subset=['i']); sh['i']=sh['i'].astype(int); sh=sh[sh.i+22<len(dates)]
def bt(ev, capital=20000, maxpos=5, topk=3, cost=0.0015, minfee=5.0, lot=100):
 eq=capital; cash=capital; pos={}; rows=[]
 for t in range(1,len(dates)):
  sig=ev[ev.i==t-1].sort_values('ratio',ascending=False).head(topk)
  for _,r in sig.iterrows():
   if len(pos)>=maxpos: break
   sym=r.symbol
   if sym in pos or sym not in O.columns: continue
   px=O[sym].iloc[t]; lim=NL[sym].iloc[t-1] if t-1<len(NL) else np.nan
   if pd.isna(px) or px<=0 or (pd.notna(lim) and px>=lim*0.995): continue
   qty=int((eq/maxpos)/(px*lot))*lot
   if qty<=0: continue
   fee=max(minfee, qty*px*cost)
   if qty*px+fee>cash: continue
   cash-=qty*px+fee; pos[sym]={'qty':qty,'entry':px,'exit':t+20,'date':dates[t]}
  for sym in list(pos):
   if pos[sym]['exit']<=t:
    px=C[sym].iloc[t]
    if pd.isna(px): continue
    qty=pos[sym]['qty']; fee=max(minfee,qty*px*cost)+qty*px*0.0005
    cash+=qty*px-fee; del pos[sym]
  mv=sum(p['qty']*C[s].iloc[t] for s,p in pos.items() if pd.notna(C[s].iloc[t])); eq=cash+mv
  rows.append((dates[t],eq,len(pos)))
 return pd.DataFrame(rows,columns=['date','equity','npos']).set_index('date')
def st(res,l):
 eq=res.equity; r=eq.pct_change().dropna(); yrs=len(r)/252; ann=(eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1; vol=r.std()*np.sqrt(252); mdd=(eq/eq.cummax()-1).min(); yr=' '.join('%d:%+.1f%%'%(y,((1+g).prod()-1)*100) for y,g in r.groupby(r.index.year)); print('%-22s ann %+5.1f%% sharpe %.2f mdd %5.1f%% | %s'%(l,ann*100,ann/vol,mdd*100,yr))
for th in [0,0.005,0.01,0.02,0.05]:
 st(bt(sh[sh.ratio>=th]),'ratio>=%.1f%%'%(th*100))
for cost in [0.001,0.0015,0.002,0.003]:
 st(bt(sh[sh.ratio>=0.02],cost=cost),'ratio2%% cost%.1f%%'%(cost*100))
