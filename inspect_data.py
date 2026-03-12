import pandas as pd, numpy as np
from pathlib import Path
path = Path('events.csv')
print('exists', path.exists())
if path.exists():
    df = pd.read_csv(path)
    print('rows', len(df), 'unique users', df['visitorid'].nunique())
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    cutoff = df['timestamp'].max() - pd.Timedelta(days=30)
    print('max timestamp', df['timestamp'].max())
    print('recent events', len(df[df['timestamp']>=cutoff]))
