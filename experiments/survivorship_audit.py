import sqlite3,pandas as pd
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=30)
for v in ['v1','v2']:
 x=pd.read_sql_query("select symbol,max(trade_date) mx,min(trade_date) mn from daily_bar where data_version=? group by symbol",c,params=(v,))
 print(v,'symbols',len(x),'max<2026', (x.mx<'2026-01-01').sum(), 'max<2025',(x.mx<'2025-01-01').sum(), 'latest',x.mx.max())
print(c.execute("select name from sqlite_master where type='table' and (name like '%delist%' or name like '%instrument%' or name like '%stock%')").fetchall())
print('instrument sample',c.execute('select * from instrument limit 3').fetchall()); c.close()
