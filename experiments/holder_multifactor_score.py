import pandas as pd,numpy as np
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet')
print(e.shape,e.columns.tolist())
print(e.groupby(e.sig_date.dt.year).size())
# rank pct within signal date; missing -> 0.5 neutral
def rp(col, asc=True):
 r=e.groupby('sig_date')[col].rank(pct=True)
 return r if asc else 1-r
R={}
R['ratio']=rp('ratio',True)
R['roe']=rp('roe',True)
R['npy']=rp('net_profit_yoy',True)
R['rev']=rp('revenue_yoy',True)
R['lowvol']=rp('vol20',False)
R['rev20']=rp('ret20',False)
R['mom20']=rp('ret20',True)
R['lowturn']=rp('turnover_rate',False)
R['pb']=rp('pb_mrq',False)
for k,v in R.items(): print(k,v.notna().mean().round(2),v.mean().round(3))
def ev(score,name):
 x=e.copy(); x['score']=score.fillna(0.5)
 top=x.sort_values(['sig_date','score'],ascending=[True,False]).groupby('sig_date').head(3)
 top['net']=top.ret  # already after 0.3% cost
 print('\n',name,'n',len(top),'avg',round(top.net.mean()*100,2))
 for y,g in top.groupby(top.sig_date.dt.year): print(' ',y,len(g),round(g.net.mean()*100,2),end=';')
 print()
 return top
ev(R['ratio'],'ratio only')
ev((R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['rev20'])/6,'MF ratio+quality+lowvol+reversal')
ev((R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol'])/5,'MF ratio+quality+lowvol')
ev((R['ratio']+R['roe']+R['npy']+R['lowvol']+R['rev20'])/5,'MF ratio+quality2+lowvol+reversal')
ev((R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['mom20'])/6,'MF ratio+quality+lowvol+momentum')
ev((R['ratio']+R['lowvol']+R['rev20'])/3,'MF ratio+lowvol+reversal')
ev((R['ratio']+R['roe']+R['npy'])/3,'MF ratio+quality')
ev((R['roe']+R['npy']+R['rev']+R['lowvol']+R['rev20'])/5,'MF quality only (no ratio)')
# score top 10%
