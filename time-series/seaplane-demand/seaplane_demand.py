# -*- coding: utf-8 -*-
"""
Created on Mon Apr  7 22:02:10 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import register_matplotlib_converters
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")

# Register converters for datetime plotting
register_matplotlib_converters()

# Load the dataset
df = pd.read_csv('SeaPlaneTravel.csv')

# Preprocess the data
df['Month'] = pd.to_datetime(df['Month'])             
df.rename(columns={'#Passengers': 'Passengers'}, inplace=True) 
df.set_index('Month', inplace=True)

# Plot the original time series
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Passengers'], label='Monthly Passengers')
plt.title('Sea Plane Monthly Passenger Traffic')
plt.xlabel('Date')
plt.ylabel('Number of Passengers')
plt.legend()
plt.grid(True)
plt.show()


# Build and fit the ARIMA model
model = ARIMA(df['Passengers'], order=(2, 1, 2))  # You can tune (p,d,q) using AIC/BIC or auto_arima
model_fit = model.fit()

# Forecast next 12 months
forecast_steps = 12
forecast = model_fit.forecast(steps=forecast_steps)

# Generate date range for forecasted values
forecast_index = pd.date_range(start=df.index[-1] + pd.DateOffset(months=1), periods=forecast_steps, freq='MS')

# Plot forecast with historical data
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Passengers'], label='Historical Data')
plt.plot(forecast_index, forecast, label='Forecasted Data', linestyle='--')
plt.title('Forecast of Sea Plane Passenger Traffic')
plt.xlabel('Date')
plt.ylabel('Number of Passengers')
plt.legend()
plt.grid(True)
plt.show()

