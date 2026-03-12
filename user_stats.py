import pandas as pd

df=pd.read_csv('events.csv')
df['timestamp']=pd.to_datetime(df['timestamp'],unit='ms')
count=df['visitorid'].value_counts().head(10)
print(count)
for u in count.index:
    print('user',u,'events',len(df[df['visitorid']==u]))
    # run recommendation logic for that user
    # compute item similarity quick

