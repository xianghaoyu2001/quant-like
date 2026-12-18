import pandas as pd,numpy as np,lightgbm as lgb
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet').copy(); e['year']=e.sig_date.dt.year
e['logcap']=np.log(e.market_cap.clip(lower=1)); e['logturn']=np.log1p(e.turnover_rate.fillna(e.turnover_rate.median())*100)
feats=['ratio','roe','net_profit_yoy','revenue_yoy','vol20','ret20','logcap','logturn','pe_ttm','pb_mrq']
tr=e[e.year<=2023].dropna(subset=['ret']); te=e[e.year>=2024].copy()
m=lgb.LGBMRegressor(n_estimators=150,learning_rate=0.03,num_leaves=8,min_child_samples=60,subsample=0.8,colsample_bytree=0.8,random_state=42,verbose=-1)
m.fit(tr[feats],tr.ret)
te['pred']=m.predict(te[feats]); top=te.sort_values(['sig_date','pred'],ascending=[True,False]).groupby('sig_date').head(3)
print('ML top3 val 2024-26 mean %.2f%%  2026 %.2f%%'%(top.ret.mean()*100,top[top.year==2026].ret.mean()*100))
print(top.groupby('year').ret.agg(['count','mean']).assign(mean=lambda x:x['mean']*100).round(2).to_string())
print('importance',pd.Series(m.feature_importances_,index=feats).sort_values(ascending=False).head(8).to_dict())
# baselines on same rows
print('all val mean %.2f%%'%(te.ret.mean()*100))
# try classify positive
m2=lgb.LGBMClassifier(n_estimators=150,learning_rate=0.03,num_leaves=8,min_child_samples=60,subsample=0.8,colsample_bytree=0.8,random_state=42,verbose=-1)
m2.fit(tr[feats],(tr.ret>0).astype(int)); te['p']=m2.predict_proba(te[feats])[:,1]; top2=te.sort_values(['sig_date','p'],ascending=[True,False]).groupby('sig_date').head(3)
print('CLS top3 val %.2f%% 2026 %.2f%%'%(top2.ret.mean()*100,top2[top2.year==2026].ret.mean()*100))
