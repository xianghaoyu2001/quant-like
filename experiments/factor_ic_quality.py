import pandas as pd,numpy as np
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet'); e['year']=e.sig_date.dt.year
feats=['ratio','roe','net_profit_yoy','revenue_yoy','vol20','ret20','turnover_rate','market_cap','pe_ttm','pb_mrq']
print('coverage'); print(e[feats].notna().mean().round(2).to_string())
print('\nSpearman IC (events, same-day rank vs ret)')
for f in feats:
 vals=[]
 for y in range(2020,2027):
  x=e[e.year==y][[f,'ret']].dropna()
  ic=x[f].rank().corr(x.ret.rank()) if len(x)>20 else np.nan
  vals.append('%d:%+.3f'%(y,ic) if pd.notna(ic) else '%d:na'%y)
 print('%-18s'%f,' '.join(vals))
# quintile spread Q5-Q1 by feature per period
print('\nQ5-Q1 mean ret by feature (all,2024-26,2026)')
for f in feats:
 out=[]
 for label,df in [('all',e),('24-26',e[e.year>=2024]),('2026',e[e.year==2026])]:
  x=df[[f,'ret']].dropna().copy()
  if len(x)<50: out.append('na'); continue
  try: q=pd.qcut(x[f],5,labels=False,duplicates='drop')
  except: out.append('na'); continue
  out.append('%+.2f'%((x[q==4].ret.mean()-x[q==0].ret.mean())*100))
 print('%-18s'%f,out)
