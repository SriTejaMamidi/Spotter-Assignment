#Importing the required modules
import pandas as pd
import numpy as np

#Reading the file
df = pd.read_csv("train-test.csv")

# Checking for missing values
print(df.isnull().sum())

#Filling the missing values now
df['weight'] = df['weight'].abs()
df['weight'] = df['weight'].fillna(df['weight'].median())

df['date'] = pd.to_datetime(df['date'])
EPOCH = df['date'].min()

df['day_index'] = (df['date'] - EPOCH).dt.days.astype(float)
doy = df['date'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
dow = df['date'].dt.dayofweek
df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
df['dow_cos'] = np.cos(2 * np.pi * dow / 7)


df = df.drop(columns=['date'])

#Keeping the required features
df = df.drop(columns=[
    'pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon',
    'market_index', 'quote_signal',
])

# Checking again to make sure there are no null values in the data
print(df.isnull().sum())
print(df.info())
