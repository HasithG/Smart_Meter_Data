# Basic Packages
import pandas as pd
import numpy as np
import datetime as dt
from pytz import timezone
import urllib
import os
import math
from scipy import stats
from scipy.signal import find_peaks, spectrogram

# Packages for Visulization
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# package for change point detection
import ruptures as rpt

# package for SAX
from saxpy.hotsax import *
from saxpy.sax import sax_via_window

# package for feature training
import tsfresh

# sklearn packages
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.cluster import KMeans

# set global variables about the time-zone (used by pandas and matplotlib)
TZ_LOCAL = 'Europe/Zurich'
plt.rcParams['timezone'] = TZ_LOCAL
plt.rcParams['figure.dpi'] = 100

# ---------------------
# Time Series Visualization of Energy Data
# ---------------------

# Define Helper Methods

def load_remote_data(url, filename, index_col):
  '''
    Loads the data from an URL and file name.
    Args:
      url: Google Drive URL to file
      filename: name of file
      index_col: the column name to set the index to
    Returns:
      data frame
  '''
  # if the data is not yet downloaded, retrieve it by URL
  if not os.path.isfile(filename):
    urllib.request.urlretrieve(url, filename)

  # load data with pandas
  df = pd.read_csv(filename, index_col=index_col)
  return df

def handle_timezones(df_smd, df_weather_daily, df_weather_hourly):
  '''
    Sets local timezones on data frames of smart meter and weather data.
    Args:
      df_smd: data frame holding smart meter data
      df_weather_daily: data frame holding daily temperature readings
      df_weather_hourly: data frame holding hourly temperature readings
  '''
  df_smd.index = pd.to_datetime(df_smd.index, format='ISO8601').tz_convert(TZ_LOCAL)
  df_weather_daily.index = pd.to_datetime(df_weather_daily.index, format='ISO8601').tz_localize('UTC')
  df_weather_hourly.index = pd.to_datetime(df_weather_hourly.index, format='ISO8601').tz_localize('UTC').tz_convert(TZ_LOCAL)

def get_household_file_ids(customer_number):
  '''
    For each customer defines the file-IDs in Google Drive.
    Args:
      customer_number: integer between 1 and 4 to identify the four example customers
    Returns:
      dictionary with file IDs for smart meter data, daily weather, and hourly weather
  '''
  return {
      1 : {'customer1_smd' : '1bQaj4Gu_rCHxKa1fQuu-yNp7ceCIrPbb', 'customer1_weather_daily' : '1qM2YguM7Ij3LHkPwplLSFQTEdYedjQ9y', 'customer1_weather_hourly' : '1qjDkM3TPmaeNEPHWMPgCkobbRVLpgcxc'},
      2 : {'customer2_smd' : '1swUbaR1960i46AGXHp1ZL3KV1uI44Kd8', 'customer2_weather_daily' : '1WQUAlz4AsMqjsg33rwoRyPko9qNHkiMz', 'customer2_weather_hourly' : '1b_Nk0gYKESw5EeBImICbg7uiIpNOpXe6'},
      3 : {'customer3_smd' : '1Cmv_oRtHx5PlHadaXhA2aqmmEOpNCnqB', 'customer3_weather_daily' : '15ErtjTLiKKMaBOv68HTgxbZ5fPEnsswF', 'customer3_weather_hourly' : '1nYOv-55n2DFpQYbcS88V2zL8-xCLlHr6'},
      4 : {'customer4_smd' : '1keacAOQGpPFYVM2MhQdaO-3c0DVtcsXl', 'customer4_weather_daily' : '1EddXm10v26MGlb0pYJgaaqemCTLGtlc_', 'customer4_weather_hourly' : '1PXdmlEZKt0mNbLJ7fWReJgmRPOAVh6EM'}
  }[customer_number]

def get_download_information(customer_number):
  '''
    For each customer get the file names and URLS for data download from Google Drive.
    Args:
      customer_number: integer between 1 and 4 to identify the four example customers
    Returns:
      dictionary with file names as keys and URLs as values
  '''
  d = {}
  for k, v in get_household_file_ids(customer_number).items():
    d[k+'.csv'] = 'https://drive.google.com/uc?id={}&export=download'.format(v)
  return d

def load_customer_data(customer_number):
  '''
    Loads the smart meter data, daily and hourly temperature readings for each of the four customers.
    Args:
      customer_number: integer between 1 and 4 to identify the four example customers
    Returns:
      sequence of df with smart meter, df with daily weather, df with hourly weather
  '''
  assert customer_number in range(1, 5), 'Customer number must be one of the following integers: 1, 2, 3, 4'
  d = get_download_information(customer_number)
  customer_id = 'customer{}_'.format(customer_number)

  # fetch data
  df_smd = load_remote_data(d[customer_id+'smd.csv'], customer_id+'smd.csv', 'Timestamp')
  df_weather_daily = load_remote_data(d[customer_id+'weather_daily.csv'], customer_id+'weather_daily.csv', 'date')
  df_weather_hourly = load_remote_data(d[customer_id+'weather_hourly.csv'], customer_id+'weather_hourly.csv', 'date_and_time')

  # handle time zones
  handle_timezones(df_smd, df_weather_daily, df_weather_hourly)

  return df_smd, df_weather_daily, df_weather_hourly

#Load Data
customer = 4 # must be an integer - can be: 1, 2, 3, 4
df_smd, df_weather_daily, df_weather_hourly = load_customer_data(customer)
print('Loaded Data successfully for customer: {}'.format(customer))


url = 'https://drive.google.com/uc?id=1bKNvlzOmm9063D-rgxC2lX1W8J-3zE5M&export=download'
df_profiles = load_remote_data(url, 'profiles.csv', 'id')

# Define Helper Functions

def plot_data(ax, df, column='Value'):
  if column is None:
    ax.plot(df)
  else:
    ax.plot(df[column])
  ax.xaxis.set_tick_params(rotation=45)
  ax.set_xlabel('Time')
  ax.set_ylabel('Energy (kWh)')
  ax.grid()

def calculate_daily_consumption(df, column='Value'):
  return df.groupby([df.index.date])[column].sum()

def plot_daily_consumption(ax, df):
  # Divide by 4 to convert 15 Wmin to 1 Wh
  ax.plot(df)
  ax.xaxis.set_tick_params(rotation=45)
  ax.set_xlabel('Day')
  ax.set_ylabel('Energy (kWh)')
  ax.set_title('Total daily consumption')
  ax.grid()

def calculate_mean_profile(df, column='Value'):
  mean_profile = df.groupby([df.index.time])[column].mean()
  mean_profile.index = mean_profile.index.map(lambda t: dt.datetime.combine(dt.datetime(year=1970, month=1, day=1), t))
  return mean_profile

def plot_mean_profile(ax, mean_profile):
  ax.plot(mean_profile)
  ax.xaxis.set_major_formatter(mdates.DateFormatter('%H'))
  ax.set_xlabel('Hour')
  ax.set_ylabel('Energy (kWh)')
  ax.set_title('Mean consumption profile')
  ax.grid()

# Create the Graphs

# define a figure with two columns and two rows
fig, ax = plt.subplots(2, 2, figsize=(15, 10))
fig.subplots_adjust(hspace=0.35)

# plot first graph
plot_data(ax[0, 0], df_smd)
ax[0, 0].set_title('Full timeseries')

# plot the second graph
plot_daily_consumption(ax[0, 1], calculate_daily_consumption(df_smd))

# plot the third graph
plot_data(ax[1, 0], df_smd.iloc[:96 * 7, :])
ax[1, 0].set_title('Single week of timeseries')
ax[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%a %d.%b."))
ax[1, 0].xaxis.set_major_locator(mdates.AutoDateLocator())

# plot the fourth graph
plot_mean_profile(ax[1, 1], calculate_mean_profile(df_smd))

plt.show()

# ------------------------
# Histograms of the Values in Time Series
# ------------------------

# define the energy intervals to use for the histogram
bins = np.linspace(0, 2.5, 100)

# calculate the distribution of energy values
df_smd_hist, _ = np.histogram(df_smd['Value'], bins=bins)

# define a figure with two columns
fig, ax = plt.subplots(1, 2, figsize=(15, 5))

# plot the histogram
ax[0].plot(bins[:-1], df_smd_hist)
ax[0].set_xlabel('Energy (kWh)')
ax[0].set_ylabel('Count')
ax[0].grid()

# plot the histogram on a logarithmic scale
ax[1].plot(bins[:-1], df_smd_hist)
ax[1].set_yscale('log')
ax[1].set_ylim(10, None)
ax[1].set_xlabel('Energy (kWh)')
ax[1].set_ylabel('Count')
ax[1].grid(which='both')

plt.show()

# ------------------------
# Multi Dimensional Visulization with Heatmaps
# ------------------------

# Define Helper Function

def create_heatmap(df, column, interval_minutes=15):
  # As we will add additional columns and do not want the original data to be affected, create copy of the original data frame
  data_df = df.copy()
  # Add columns for date and time
  data_df["date"] = df.index.date
  data_df["time"] = df.index.time
  # Define a function that handles duplicate values which can occur in local time due to daylight savings time
  # Using only the first datapoint instead of summing avoids unrealistically height demand
  get_first = lambda x: x.iloc[0]
  # Pivot dates and times to create a two dimensional representation
  data = data_df.pivot_table(index='time', columns='date', values=column, aggfunc=get_first, dropna=False)
  return data

# Create the Figure

hm = create_heatmap(df_smd, column='Value')

fig_hm, ax_hm = plt.subplots(1, 1, figsize=(10, 5))
# Seaborn has a function to plot the dataframe including time labels for the axes
sns.heatmap(hm, ax=ax_hm, cbar_kws={'label': 'Energy (kWh)'})

plt.show()

# ------------------------
# 3D Heatmap
# ------------------------

# create a 3d figure
fig = plt.figure(figsize=(10, 6))
ax = plt.subplot(111, projection='3d')

# Create meshgrid
X, Y = np.meshgrid(np.arange(hm.shape[1]), np.arange(hm.shape[0]))

# Plot the surface
plot = ax.plot_surface(X=X, Y=Y, Z=np.nan_to_num(hm.values), cmap='YlGnBu_r')

# set tick every three hours for the time axis
ax.set_yticks(ticks=range(0, 97, 3 * 4))
ax.set_yticklabels(labels=range(0, 25, 3))
ax.set_ylabel('time')

# set ticks for the date axis based on the heatmap above
ax.set_xticks(ax_hm.get_xticks()[::10])
ax.set_xticklabels(ax_hm.get_xticklabels()[::10], rotation=5)
ax.set_xlabel('date')

# Remove gray panes and axis grid
ax.xaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('white')
ax.yaxis.pane.fill = False
ax.yaxis.pane.set_edgecolor('white')
ax.zaxis.pane.fill = False
ax.zaxis.pane.set_edgecolor('white')
ax.grid(False)
# Remove z-axis
ax.zaxis.line.set_lw(0.)
ax.set_zticks([])
# ax.set_zlabel('Energy (kWh)')

fig.colorbar(plot, ax=ax, label='Energy (kWh)')

plt.show()

# ------------------------
# Annotating Additional Context Information
# ------------------------

import os
import sys
import subprocess

# Repo settings
repo_url = "https://github.com/bitstoenergy/iclr-smartmeteranalytics"
repo_dir = "iclr-smartmeteranalytics"

# Clone only if not already present
if not os.path.exists(repo_dir):
    print("Cloning repository...")
    subprocess.run(["git", "clone", "--depth", "1", repo_url])
else:
    print("Repository already exists, using local copy.")

# Add repo to Python path
sys.path.append(repo_dir)

# Try importing
import smartmeteranalytics as sma
print("smartmeteranalytics imported successfully.")

df_smd_filled = df_smd.asfreq("15min", fill_value=pd.NA) * 4  # convert to power
fig = sma.HeatmapFigure(df_smd_filled, 'Value', figsize=(14, 8))
plt.show()

# ------------------------
# Aggregated Demand
# ------------------------

fig, ax = plt.subplots(1, 1, figsize=(10, 5))

# calculate the daily demand of the heat pump and the other appliances
daily_hp = df_smd.groupby([df_smd.index.date])['Value_HeatPump'].sum()
daily_other = df_smd.groupby([df_smd.index.date])['Value_OtherAppliances'].sum()

# create the stacked plot
ax.stackplot(daily_other.index, daily_other, daily_hp, labels=['Other appliances', 'Heat pump'])

ax.set_xlabel('Day')
ax.set_ylabel('Energy (kWh)')
ax.set_title('Total daily consumption')
ax.legend()
plt.show()

# --------------------------------
# Preprocessing - Handle Data with Different TimeStamps
# --------------------------------

# DEFINE HELPER FUNCTION

def merge_smd_with_weather(df_smd, df_weather, hourly=False):
  '''
    Merges a weather data frame into the data frame containing the smart meter data.
    Can cope with daily and hourly weather.
    NOTE: assumes that parameters df_smd and df_weather have the timestamps as index and that they are of type pd.datetime
    Args:
      df_smd: the pandas data frame holding smart meter data
      df_smd: the pandas data frame holding weather data
      hourly: boolean to set to True if the weather data is in hourly resolution, otherwise assuming daily
    Returns:
      copy of the SMD data frame with the weather observations merged into it as additional columns
  '''

  # as we will add additional columns and do not want the original data to be affected, create copies of the original data frames
  df_smd_copy = df_smd.copy()
  df_weather_copy = df_weather.copy()

  # for merging convert the time zones back to UTC
  df_smd_copy.index = df_smd_copy.index.tz_convert('UTC')
  df_weather_copy.index = df_weather_copy.index.tz_convert('UTC') # for merging set to UTC

  # change the index to a multi index that distinguished between date and hour
  df_smd_copy.index = pd.MultiIndex.from_arrays(arrays=[df_smd_copy.index.date, df_smd_copy.index.hour], names=['date_temp', 'hour_temp'])
  df_weather_copy.index = pd.MultiIndex.from_arrays(arrays=[df_weather_copy.index.date, df_weather_copy.index.hour], names=['date_temp', 'hour_temp'])

  # merge the weather data into the smart meter data
  # (differs for hourly and daily weather data)
  if hourly:
    df_combined = df_smd_copy.merge(df_weather_copy, on=['date_temp', 'hour_temp'])
  else:
    df_combined = df_smd_copy.merge(df_weather_copy, on=['date_temp'])

  # reset the index to the original index in the SMD data frame
  df_combined.reset_index(inplace=True, drop=True) #first flatten everything
  df_combined.index = df_smd.index # now reset the index to the original data frame

  return df_combined

# ADDING TEMPERATURES TO SMD

# add daily temperatures
df_combined = merge_smd_with_weather(df_smd, df_weather_daily, hourly=False)

# add hourly temperatures
df_combined = merge_smd_with_weather(df_combined, df_weather_hourly, hourly=True)

print(df_combined)

# calculate correlation across all days
corr = stats.pearsonr(df_combined['Value'], df_combined['daily_avgtemp'])
print('Correlation across all days:', np.round(corr[0], 3))

# --------------------------------
# Heating Degree Day Boxplot
# --------------------------------

# DEFINE HELPER FUNCTION
def calculate_heating_degree_day(df, temp_column='daily_avgtemp', room_temp=20.0, heating_limit_temp=12.0):
  '''
      Calculates heating degree day values and adds them as additional column to the data frame.
      Args:
          df_weather: data frame (must contain temperature readings)
          temp_column: string defining the column name of the average temperature value per day
          room_temp: assumed room temperature (in Switzerland, usually 20 degrees Celsius)
          heating_limit_temp: heating limit temperature (in Switzerland, usually 12 degrees Celsius)
      Returns:
          the given data frame with an additional column
  '''
  df = df.copy()
  df['heating_degree'] = np.where(df[temp_column] < heating_limit_temp, room_temp - df[temp_column], 0)
  df.loc[df[temp_column].isnull(), 'heating_degree'] = np.nan
  return df

# APPLY CALCULATIONS

# calculate the degree day for each observation
df_hd = calculate_heating_degree_day(df_combined, temp_column='daily_avgtemp', room_temp=20.0, heating_limit_temp=12.0)

# calculate correlation of energy with heating degree
corr = stats.pearsonr(df_hd['Value'], df_hd['heating_degree'])
print('Correlation of energy with heating degree:', np.round(corr[0], 3))

# plot bot plots that group the observations over degree days
fig, ax = plt.subplots(figsize=(14, 5))
sns.boxplot(data=df_hd, x='heating_degree', y='Value', ax=ax)
ax.set_xlabel('Heating degree (\u00B0C)')
ax.set_ylabel('Total Daily Energy (kWh)')
plt.show()

# group the observations by degree day and calculate statistics for each degree day
df_median = df_hd.groupby(by=['heating_degree']).median().reset_index()[['heating_degree', 'Value']].rename(columns={'Value': 'median'})
df_mean = df_hd.groupby(by=['heating_degree']).mean().reset_index()[['heating_degree', 'Value']].rename(columns={'Value': 'mean'})
df_std = df_hd.groupby(by=['heating_degree']).std().reset_index()[['heating_degree', 'Value']].rename(columns={'Value': 'std'})
df_count = df_hd.groupby(by=['heating_degree']).count().reset_index()[['heating_degree', 'Value']].rename(columns={'Value': 'observations'})

# combine all statistics
df_grouped = pd.merge(df_median, df_mean, on='heating_degree', how='left')
df_grouped = pd.merge(df_grouped, df_std, on='heating_degree', how='left')
df_grouped = pd.merge(df_grouped, df_count, on='heating_degree', how='left')
print(df_grouped)

# --------------------------------
# Additional Columns to the DataFrame Describing the Time of Day or Seasons, etc.
# --------------------------------

# DEFINE HELPER FUNCTION
def add_descriptive_columns(df, basic=True, seasons=True, weekday=True, daytime=True):
  '''
      Creates a copy of the SMD data frame and adds additional descriptive columns.
      NOTE: assumes that the timestamp is set as index of the data frame and is of type pd.datetime
      Args:
          df: data frame holding the smart meter data
          basic: boolean to set to True if very basic information should be added
          seasons: boolean to set to True if the seasons should be added
          weekday: boolean to set to True if distinction between weekend and weekday should be added
          daytime: boolean to set to True if the time of day should be added (e.g. morning vs evening)
      Returns:
          processed copy of the data frame with additional columns
  '''

  # create a copy of the data frame as we do not want the original data to be affected
  df = df.copy()

  # add some basic columns
  df['date'] = df.index.date
  df['time_utc'] = df.index.tz_convert('UTC').time
  df['year'] = df.index.year
  df['month'] = df.index.month
  df['week'] = df.index.isocalendar().week
  df['dayOfWeek'] = df.index.dayofweek
  df['hour_utc'] = df.index.tz_convert('UTC').hour
  df['minute'] = df.index.minute

  # mapping months to seasons: 1- winter, 2-spring, 3-summer, 4-autumn
  if seasons:
    seasons = {1: 1, 2: 1, 3: 2, 4: 2, 5:2, 6:3, 7:3, 8:3, 9:4, 10:4, 11:4, 12:1} # maps months to seasons:
    df['season'] = df['month'].map(seasons, na_action=None)
    df['winter'] = np.where(df['season'] == 1, True, False)
    df['spring'] = np.where(df['season'] == 2, True, False)
    df['summer'] = np.where(df['season'] == 3, True, False)
    df['autumn'] = np.where(df['season'] == 4, True, False)
    df['transitionperiod'] = np.where((df['season'] == 2) | (df['season'] == 4), True, False)

  # mapping to descriptive times of the day
  if weekday:
    df['weekday'] = np.where(df['dayOfWeek'] <=4, True, False)
    df['weekend'] = np.where(df['dayOfWeek'] >=5, True, False)

  # add the time of day
  if daytime:
    df['morning'] = np.where(df['hour_utc'].between(6, 10, inclusive='left'), True, False)
    df['noon'] = np.where(df['hour_utc'].between(10, 14, inclusive='left'), True, False)
    df['afternoon'] = np.where(df['hour_utc'].between(14, 18, inclusive='left'), True, False)
    df['evening'] = np.where(df['hour_utc'].between(18, 23, inclusive='left'), True, False)
    df['day'] = np.where(df['hour_utc'].between(6, 23, inclusive='left'), True, False)
    df['night'] = np.where((df['hour_utc'] >= 23) | (df['hour_utc'] < 6), True, False)

  if not basic:
    df.drop(columns=['date', 'time_utc', 'year', 'month', 'week', 'dayOfWeek', 'hour_utc', 'minute'], inplace=True)
  return df

# APPLY HELPER FUNCTION
# let's add some information about the seasons
df_add = add_descriptive_columns(df_smd, basic=False, seasons=True, weekday=False, daytime=True)
print(df_add)

# now let's for example compare the mean consumption of summer vs. winter
print('Mean energy consumption in summer per 15 min:', np.round(df_add[df_add['summer']]['Value'].mean(), 3))
print('Mean energy consumption in winter per 15 min:', np.round(df_add[df_add['winter']]['Value'].mean(), 3))

# ---------------------
# Standard Scaler
# ---------------------

# copy data to not affect original data
df_norm = df_smd.copy()

# apply standard scaler
np_vals = df_smd['Value'].values.reshape(-1, 1)
scaler = StandardScaler().fit(np_vals)
np_vals = scaler.transform(np_vals)

# assign normalized values to new column
df_norm['Value_Scaled'] = np_vals.flatten()
print(df_norm)

# VISUALIZE RESULT
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
days = 50
df_norm.iloc[:96*days]['Value'].plot(ax=ax[0])
df_norm.iloc[:96*days]['Value_Scaled'].plot(ax= ax[1], color='orange')
ax[0].set_title('Original Values')
ax[0].set_ylabel('Energy (kWh)')
ax[1].set_title('Normalized Values by Standard Scaler')
ax[1].set_ylabel('Normalized values (a.u.)')
plt.show()

# --------------------------------
# Downsampling
# --------------------------------


# define the pandas keys for the most common resolution changes
resolution_dict = {
    'daily': '1D',
    '30min' : '30min',
    'hourly' : '1H',
    'monthly' : '1M',
    'yearly' : '1Y'
}

# choose your resolution and resample
resolution = 'daily'
df_resampled = df_smd.resample(resolution_dict[resolution]).sum()
print(df_resampled)

# --------------------------------
# Interpolation for Missing Data
# --------------------------------

# take a segment of data points
start = 0
stop = 40
start_missing = 18
stop_missing = 22
excerpt = df_smd.iloc[start:stop].copy()

# remove data for 4 consecutive data points
missing = excerpt.copy()
missing['Value'].iloc[start_missing:stop_missing] = np.nan

# create figure
fig, ax = plt.subplots(figsize=(14, 5))

# plot different interpolations
ax.plot(excerpt['Value'], label='original data')
ax.plot(missing['Value'].interpolate().iloc[start_missing - 1:stop_missing + 1], label='linear')
ax.plot(missing['Value'].interpolate(method='polynomial', order=3).iloc[start_missing - 1:stop_missing + 1], label='polynomial')
ax.plot(missing['Value'].interpolate(method='spline', order=3).iloc[start_missing - 1:stop_missing + 1], label='spline')
ax.axvspan(excerpt.index[start_missing - 1], excerpt.index[stop_missing], color='red', alpha=0.1)

# additional formatting and show plot
ax.xaxis.set_major_locator(mdates.HourLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
ax.xaxis.set_minor_locator(mdates.MinuteLocator(range(15, 60, 15)))
ax.xaxis.set_minor_formatter(mdates.DateFormatter(":%M"))
ax.tick_params(axis='x', which='minor', labelsize=8, colors='grey')
ax.grid()
ax.set_xlabel('Time')
ax.set_ylabel('Energy (kWh)')
ax.legend()
plt.show()

# we randomly remove 5% of the data
indices = np.random.choice(len(df_smd.index), size=int(0.05 * len(df_smd.index)), replace=False)
masked_df = df_smd['Value'].copy()
masked_df[indices] = np.nan

# define the parameters for the different interpolations
parameters = [
    {'method': 'linear', 'order': None},
    {'method': 'polynomial', 'order': 3},
    {'method': 'polynomial', 'order': 5},
    {'method': 'spline', 'order': 3},
]

# calculate the mean absolute error of each interpolation
print('Mean absolute error: \n')
masked_df.fillna(method='ffill', inplace=True)
for d in parameters:
    print(d['method'] + ':', np.round(mean_absolute_error(masked_df.interpolate(**d), df_smd['Value']), 4))

# for comparison simply fill with zero
print('fill zeros:', np.round(mean_absolute_error(masked_df.fillna(0), df_smd['Value']), 4))

# --------------------------------
# Outlier Detection with Hampel Filtering
# --------------------------------

# DEFINE HELPER FUNCTION

def hampel_filter(series, window_size, n_sigmas=3):
  '''
  Implementation based on https://towardsdatascience.com/outlier-detection-with-hampel-filter-85ddf523c73d
  '''
  k = 1.4826  # scale factor for Gaussian distribution

  # make a new series in which we overwrite the outliers
  new_series = series.copy()

  # calculate the median of the data in the neighborhood
  rolling_median = series.rolling(window=2 * window_size, center=True).median()

  # calculate the median absolute difference to estimate the spread of the distribution
  rolling_mad = k * series.rolling(window=2 * window_size, center=True).apply(
      lambda x: np.median(np.abs(x - np.median(x)))
  )

  # calculate the deviation of each point from the median
  diff = np.abs(series - rolling_median)

  # select values that deviate more than n_sigma from the mad and replace them with the median
  mask = diff > (n_sigmas * rolling_mad)
  new_series[mask] = rolling_median[mask]

  print('Share of outliers in the series:', mask.mean())

  return new_series, mask

# APPLY FILTERING

# apply filter to one month of data
excerpt = df_smd['Value'].iloc[:96 * 30]
filtered, mask = hampel_filter(excerpt, 15)


fig, ax = plt.subplots(figsize=(14, 5))
# plot the filtered time series
ax.plot(filtered, label='Filtered data')
# plot dots for the filtered out data
ax.scatter(excerpt.index[mask], excerpt[mask], c='r', label='Original data points')
ax.set_xlabel('Time')
ax.set_ylabel('Energy (kWh)')
ax.legend()

# Magnify a section of the data
start = int(1.5 * 96)
stop = start + 50
axins = ax.inset_axes([-0.4, 0.4, 0.33, 0.57])
# plot the filtered data
axins.plot(filtered.index[start:stop], filtered[start:stop])
axins.scatter(excerpt.index[mask], filtered[mask])
# plot the original data
axins.scatter(excerpt.index[mask], excerpt[mask], c='r')
axins.plot([excerpt.index[mask][0], excerpt.index[mask][0]],
           [filtered[mask][0], excerpt[mask][0]], ls='--', c='r')

axins.set_xlim(excerpt.index[start], excerpt.index[stop])
axins.set_ylim(0, 2.5)
axins.set_xticklabels([])
axins.set_yticklabels([])
ax.indicate_inset_zoom(axins, edgecolor="black")

plt.show()

# --------------------------------
# Base Load Estimation
# --------------------------------

# DEFINE HELPER FUNCTION
def estimate_baseload(df, val_share_included=0.2):
  '''
      Estimates the standby-/baseload of a data frame containing smart meter data.
      Baseload is assumed to be the first kWh-value of whole df that is > mean+3*std of ascendingly sorted kWh values to be considered (as given by val_share_included)
      Args:
          val_share_included: percentage of ascendingly sorted kWh-values to be considered for calculating mean and std
      Returns:
          float representing the calculated baseload
  '''

  # NOTE: current approach is rather naive and suitable for aggregated smart meters

  # copy the data frame and sort it ascendingly
  df_sorted = df.copy().sort_values(by='Value', ascending=True)

  # decide for the cut-off of values to be considered
  stop_index = math.ceil(val_share_included * len(df))

  # calculate mean and standard deviation
  mean = df_sorted[:stop_index]['Value'].mean()
  std = df_sorted[:stop_index]['Value'].std()

  # estimate the baseload and return it as rounded value
  baseload = df_sorted[df_sorted['Value'] > mean+3*std]['Value'].iloc[0]
  return round(baseload, 4)

# APPLY BASELOAD ESTIMATION
# estimate the baseload
baseload = estimate_baseload(df_smd, val_share_included=0.2)
print('Estimated baseload:', baseload)

# PLOT ENERGY CONSUMPTION AND BASELOAD
# let's see what this looks like in a plot
fig, ax = plt.subplots(figsize=(12,3))
df_sub = add_descriptive_columns(df_smd, seasons=True)
days = 7
df_sub = df_sub[df_sub['winter']].iloc[:96*days]
ax.plot(df_smd['Value'], label='energy consumption')
ax.axhline(y=baseload, color='red', label='baseload ({})'.format(baseload))
ax.axhspan(ymin=0, ymax=baseload, color='red', alpha=0.3)
ax.legend()
ax.grid(alpha=0.2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d.%b."))
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
plt.show()

#----------------------
# Square Root Transformation for enhancing Small Activities
#----------------------

# apply square root transformation
df_sqrt = np.sqrt(df_smd)

# CREATE HEATMAPS FOR COMPARISON
# NOTE: we use the heatmap function introduced earlier
# create figure
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

# first plot
sns.heatmap(create_heatmap(df_smd, column='Value'), ax=ax[0])
ax[0].set_title('Original Data')

# second plot
sns.heatmap(create_heatmap(df_sqrt, column='Value'), ax=ax[1])
ax[1].set_title('Square Root Transform')

plt.tight_layout()
plt.show()

#------------------------
# Detecing Switching Activities
#------------------------

def calculate_second_differences(df, column='Value'):
  '''
      Calculates the difference of consumption of measurement t0 to t-2 and assigns it to time point t0.
      Adds these as separate column to the data frame - column named second_diff
      Args:
          df: data frame to be analyzed containing smart meter data
      Returns:
          returns copy of df where a new column named "second_diff" is available
              NOTE: first two values are NAN, because for these the previous measurements to not exist
  '''
  # copy data frame as original data should not be affected
  df = df.copy()
  # get consumption as vector
  np_cons = df[column].values
  # shift the consumption by two indices
  np_cons_shifted = np.roll(np_cons, 2)
  # subtract the shifted vector from the original one
  np_diff = np_cons - np_cons_shifted
  # replace the first two elements by NAN because there were actually no measurements to be subtracted
  np_diff[:2] = np.nan
  # add the differences again to the data frame
  df['second_diff'] = np_diff

  return df

def calculate_peaks_on_second_differences(df, prominence=None):
    '''
        Calculates the peaks on the second differences and adds a boolean indication as separate column called second_diff_peak.
        NOTE: it uses the absolute values of the differences to calculate peaks because the peak detection would ignore local minima.
        Args:
            df: data frame holding the calculated second difference values (assumed to be in column named second_diff)
            prominence: prominence parameter as defined in scipy.signal.find_peaks
        Returns:
            copy of df with additional column "second_diff_peak"
    '''

    # copy data frame as original data should not be affected
    df = df.copy()
    # get the local extrema on the absolute differences by peak detection
    np_peaks_indices = find_peaks(np.abs(df['second_diff'].values), prominence=prominence)[0]
    # mark in original data frame if the value is a peak or not
    df['second_diff_peak'] = False
    df.loc[df.iloc[np_peaks_indices].index, 'second_diff_peak'] = True
    return df

# APPLY SWITCHING DETECTION

# apply the second differences calculation
df_diff = calculate_second_differences(df_smd)

# apply peak detection to second differences
df_diff = calculate_peaks_on_second_differences(df_diff, prominence=0.2)

# PLOT TIMESERIES WITH IDENTIFIED SWITCHINGS
# create figure
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# select indices and values of found peaks
days = 7
df_sub = df_diff.iloc[:96*days]
indices = df_sub[df_sub['second_diff_peak']].index
peak_vals = df_sub.loc[indices, 'Value'].values
diff_vals = df_sub.loc[indices, 'second_diff'].values

# first plot: original time series
ax[0].plot(df_sub['Value'], label='original data')
ax[0].scatter(indices, peak_vals, color='orange', label='all switches found') # mark the found peaks
ax[0].legend()
ax[0].grid(alpha=0.3)
ax[0].set_title('Time Series showing original smart meter data and switching operations detected')

# second plot: second differences
ax[1].plot(df_sub['second_diff'], label='Second differences', color='green')
ax[1].scatter(indices, diff_vals, color='orange', label='prominent switches found') # mark the found peaks
ax[1].legend()
ax[1].grid(alpha=0.3)
ax[1].set_title('Time Series showing second differences and peaks detected')

plt.show()

# PLOT DISTRIBUTIONS

# create figure
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# plot the distributions of all second differences
np_diff = df_diff['second_diff'].values
weights = np.ones(len(np_diff)) / len(np_diff)
ax[0].hist(np_diff, bins=100, weights=weights, color='green')
ax[0].set_xlabel('Second Difference Value')
ax[0].set_ylabel('Relative Count')
ax[0].grid(alpha=0.3)
ax[0].set_title('All second differences')

# plot the distributions of only of the peak second differences
np_diff = df_diff[df_diff['second_diff_peak']]['second_diff'].values
weights = np.ones(len(np_diff)) / len(np_diff)
ax[1].hist(np_diff, bins=100, weights=weights, color='orange')
ax[1].set_xlabel('Second Difference Value')
ax[1].set_ylabel('Relative Count')
ax[1].grid(alpha=0.3)
ax[1].set_title('Prominent second differences (peaks)')

plt.tight_layout()
plt.show()

#------------------------
# Sliding Window Approach
#------------------------

# select a window size
window_size = 4

# apply a sliding window with maximum calculation (i.e. rolling mean)
df_sliding = df_smd.rolling(window_size).max().round(2)

# create figure to show the time series before and after sliding window
fig,ax = plt.subplots(1, 2, figsize=(12, 4))

# plot original data
plot_data(ax[0], df_smd.iloc[192:384])
ax[0].set_title('Original Data')
ax[0].grid(alpha=0.3)

# plot sliding window data
plot_data(ax[1], df_sliding.iloc[192:384])
ax[1].set_title('Applied Sliding Window with Max Calculation')
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

#----------------------
# Feature Extraction using tsfresh
#----------------------

from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh import extract_features
if __name__ == "__main__": 
    # copy the smart meter data to not affect the original data
    df_copy = df_smd.copy()

    # make sure that the data frame is sorted
    df_copy.sort_index(inplace=True)

    # NOTE: tsfresh requires an ID-column to know which time series refers to which ID
    # hence you could also combine the features extraction for data of multiple smart meters
    # but here let's add the date as separate column and use it as ID to extract daily features
    df_copy['date'] = df_copy.index.date
    df_copy['time'] = df_copy.index

    # for the sake of speeding up the process, let's select ten random days and remove the rest
    dates = np.random.choice(df_copy['date'].unique(), size=10)
    df_copy = df_copy[df_copy['date'].isin(dates)]

    df_copy.fillna(method='ffill', inplace=True)


    # now extract all available features
    df_features = extract_features(df_copy, column_id='date', column_sort='time', default_fc_parameters=EfficientFCParameters(),   n_jobs=0, show_warnings=False, disable_progressbar=True)
    print('Number of extracted features:', len(df_features.columns.values))

    # show the feature data frame
    print(df_features)

#------------------------
# Detecting Peaks in Distribution
#------------------------


# define the bin width and number of bins of histogram
binwidth = 0.02  # kWh
bins = np.arange(0, 3, binwidth)

# calculate the distribution of energy values
df_smd_hist, _ = np.histogram(df_smd['Value'], bins=bins)

# require width of 2.5*0.02kWh = 50Wh
peaks, peak_properties = find_peaks(df_smd_hist, prominence=3, width=2.5)

# create figure
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(bins[:-1], df_smd_hist)

# mark regions around peaks in blue
i = 1
for p, w in zip(peaks, peak_properties['widths']):
  ax.axvspan(bins[int(p - w / 2) + 1], bins[int(p + w / 2) + 1], alpha=0.2, label='Peak {}'.format(i))
  i += 1

# mark peaks with read cross
ax.scatter(bins[peaks], df_smd_hist[peaks], color='red', marker='x')

# adjust formatting and show figure
ax.set_yscale('log')
ax.grid(which='both')
ax.legend()
ax.set_xlabel('Energy (kWh)')
ax.set_ylabel('Count (Logarithmic Scale)')
plt.show()

#----------------------
# Frequency based Methods for Low Resolution Data
#----------------------

from scipy.fft import fft, fftfreq
from scipy import signal

# define time sampling interval in hours
T = 0.25

# calculate fft
yf = fft(df_smd['Value'].to_numpy()).real
# calculate fft frequencies
xf = fftfreq(len(df_smd), T)[:len(df_smd) // 2]

# plot fft (excluding fist data point)
fig, ax = plt.subplots()
ax.plot(xf[1:len(df_smd) // 2], yf[1:len(df_smd) // 2])
ax.set_xlabel('Frequency (1/h)')
ax.set_ylabel('Amplitude')
ax.set_title('FFT Spectrum')
ax.grid()
plt.show()

# plot spectrogram
fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=False)
# sample frequency in 1 / hours
fs = 1 / 0.25
f, t, Sxx = spectrogram(df_smd['Value'].to_numpy(), fs)
ax[0].pcolormesh(t, f, Sxx, shading='gouraud', cmap='Spectral_r')
ax[0].set_ylabel('Frequency (1/h)')
ax[0].set_title('Spectrogram')
ax[0].set_xticks([])
# plot original data for comparison
ax[1].plot(df_smd['Value'])
ax[1].set_xlim(df_smd.index[0], df_smd.index[-1])
ax[1].set_xlabel('Time')
ax[1].set_ylabel('Energy (kWh)')

fig.subplots_adjust(hspace=0.05)
plt.show()

#----------------------
# Non Intrusive Load Monitoring - Linear Regression
#----------------------

# Use season features from above
df_add = add_descriptive_columns(df_smd, basic=False, seasons=True, weekday=False, daytime=False)
X = df_add[['Value', 'summer', 'winter', 'autumn', 'spring']].to_numpy()
y = df_add['Value_HeatPump'].to_numpy()

# Fit the linear regression model to the first year
reg = LinearRegression().fit(X[:365 * 96], y[:365 * 96])
# Predict rest of the data
y_pred = reg.predict(X[365 * 96:])

# Report performance and compare to a naive guess of no heat pump activity
print('Fit Score:', reg.score(X[:365 * 96], y[:365 * 96]))
print('MAE prediction:', mean_absolute_error(y_pred, y[365 * 96:]))
print('MAE naive:', mean_absolute_error(np.zeros_like(y[365 * 96:]), y[365 * 96:]))

#----------------------
# Non Intrusive Load Monitoring - Simple Neural Network
#----------------------

from sklearn.neural_network import MLPRegressor

# Setup network model
reg = MLPRegressor(hidden_layer_sizes=(100, 100), solver='adam', random_state=1, max_iter=500)

# Fit training data
reg.fit(X[:365 * 96], y[:365 * 96])
# Predict rest of the data
y_pred = reg.predict(X[365 * 96:])

# Report performance
print('Fit Score:', reg.score(X[:365 * 96], y[:365 * 96]))
print('MAE prediction:', mean_absolute_error(y_pred, y[365 * 96:]))

#----------------------
# Non Intrusive Load Monitoring - Rule Based Heuristics
#----------------------

# As we will add columns to the df, make a copy
df_disag = df_smd.copy()

# show heatmap
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
sns.heatmap(create_heatmap(df_disag, column='Value'), ax=ax)
ax.set_title('Original measurements')
plt.show()

# Threshold data at 0.5 kWh corresponding to a minium power of 2kW. We can derive this value from the height of the peak in the mean demand profile.
# Create a binary mask based on the thresholding.
df_disag['mask_threshold'] = (df_disag['Value'] > 0.5).astype(int)

# Plot the mask
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
sns.heatmap(create_heatmap(df_disag, column='mask_threshold'), ax=ax)
ax.set_title('Binary mask based on threshold')
plt.show()

# Shift data by 12 hours such that activations fall within the same day. This makes handling the data easier and we shift them back later.
df_disag.index += dt.timedelta(hours=12)

# In the binary mask, we find all "plateaus" - intervals of 1s separated by 0s
# We require the length to be at least 45 minutes
_, plateau_properties = find_peaks(df_disag['mask_threshold'], plateau_size=3, prominence=0.1)
# The left_edges of the plateaus are the times of the activations
left_edges = plateau_properties["left_edges"]

# Find the highest peak in the distribution of activation times. This will be the regular edge observed in the data.
bins = np.arange(0, 96)
hist, _ = np.histogram(df_disag.index[left_edges].hour * 4 + df_disag.index[left_edges].minute // 15, bins=bins)
peaks, peak_properties = find_peaks(hist, prominence=1)
peak_activation_time = peaks[peak_properties['prominences'].argmax()]

# Plot the distribution of start times and the identified peak.
fig, ax = plt.subplots()
# just for visualization we shift back the data
ax.plot(bins[:-1] / 4, list(hist[4 * 12 :]) + list(hist[:4 * 12]))
ax.scatter(bins[peak_activation_time + 4 * 12 - 1] / 4, hist[peak_activation_time], marker='x', color='r')
ax.set_title('Distribution of start times of detected activations')
ax.set_xlabel('Hour')
ax.set_ylabel('Count of activations with given start time')
plt.show()

# Set values before the edge to zero. We allow up to one hour before the peak.
df_disag['mask_regularity'] = df_disag['mask_threshold']
df_disag.loc[df_disag.index.hour < peak_activation_time // 4, 'mask_regularity'] = 0

# Shift back the time for the plot
df_disag.index += dt.timedelta(hours=12)

fig, ax = plt.subplots(1, 1, figsize=(7, 5))
sns.heatmap(create_heatmap(df_disag, column='mask_regularity'), ax=ax)
ax.set_title('Mask based on threshold and only containing activations with a start time around the identified peak')
plt.show()

# shift the time forward again for further processing
df_disag.index += dt.timedelta(hours=12)

# new column for the masked out data for every day
df_disag['mask_daily'] = 0.0
# new colum for the energy consumption of the regular activations
df_disag['profile'] = 0.0

# on each day re-calculate the plateaus
for date, df in df_disag.groupby(df_disag.index.date):
  _, plateau_properties = find_peaks(df['mask_regularity'], plateau_size=3, prominence=0.1)
  left_edges = plateau_properties["left_edges"]
  right_edges = plateau_properties["right_edges"]

  # take the first plateau as the activation
  if len(left_edges) > 0:
    le = left_edges[0]
    ri = right_edges[0]
    date_obj = date
    start = dt.datetime.combine(date_obj, dt.time(hour=le // 4, minute=le % 4 * 15))
    end = dt.datetime.combine(date_obj, dt.time(hour=ri // 4, minute=ri % 4 * 15))
    df_disag.loc[timezone(TZ_LOCAL).localize(start):timezone(TZ_LOCAL).localize(end), 'mask_daily'] = 1

    # Estiamte the consumption during the activation as the energy difference at switch-on and switch-off
    # This should capture the energy amount added by the activation.
    diff_on = df_disag.loc[timezone(TZ_LOCAL).localize(start) + dt.timedelta(minutes=15), 'Value'] \
           - df_disag.loc[timezone(TZ_LOCAL).localize(start) - dt.timedelta(minutes=15), 'Value']
    diff_off = df_disag.loc[timezone(TZ_LOCAL).localize(end) - dt.timedelta(minutes=15), 'Value'] \
           - df_disag.loc[timezone(TZ_LOCAL).localize(end) + dt.timedelta(minutes=15), 'Value']
    df_disag.loc[timezone(TZ_LOCAL).localize(start):timezone(TZ_LOCAL).localize(end), 'profile'] = max(np.mean([diff_on, diff_off]), 0)

# Shift back the time
df_disag.index += dt.timedelta(hours=12)

# Plot heatmaps
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
sns.heatmap(create_heatmap(df_disag, column='mask_daily'), ax=ax)
ax.set_title('Mask based on threshold and regular activation on every day')
plt.show()

fig, ax = plt.subplots(1, 1, figsize=(7, 5))
sns.heatmap(create_heatmap(df_disag, column='profile'), ax=ax)
ax.set_title('Final extracted activation profile')
plt.show()

#----------------------
# Estimating Load Shifting Potential of Disaggregated Appliances
#----------------------

# Calculate daily values
# here we could use outlier detection to make sure our disaggregation result are reasonable
daily_boiler = calculate_daily_consumption(df_disag, column='profile')
daily_total = calculate_daily_consumption(df_disag, column='Value')

fig, ax = plt.subplots(4, 1, figsize=(14, 14))

# Daily energy
ax[0].plot(daily_boiler)
ax[0].set_ylabel('Energy (kWh)')
ax[0].set_title('Daily boiler energy consumption')

# Daily energy share
ax[1].plot(daily_boiler / daily_total * 100)
ax[1].set_ylabel('Share (%)')
ax[1].set_title('Daily share of total energy')

# Daily operating hours
ax[2].plot(df_disag.groupby([df_disag.index.date])['mask_daily'].sum() / 4)
ax[2].set_ylabel('Hours')
ax[2].set_title('Daily operating hour')

# Daily peak contribution (percent of demand at peak of day)
# get the index of the peak on every day
daily_peak_mask = df_disag.groupby([df_disag.index.date])['Value'].transform(max) == df_disag['Value']
# plot the share of boiler consumption during the peak times
ax[3].plot((df_disag['profile'] / df_disag['Value'])[daily_peak_mask] * 100)
ax[3].set_ylabel('Share (%)')
ax[3].set_title('Daily share of peak consumption')

ax[-1].set_xlabel('Time')
fig.tight_layout()
plt.show()


# Calculate metrics for full time span
print('Share of boiler consumption:', df_disag['profile'].sum() / df_disag['Value'].sum())
print('Peak reduction without boiler:', (df_disag['Value'] - df_disag['profile']).max() / df_disag['Value'].max())

# ----------------------------
# Offline Change Point Detection
# ----------------------------

# APPLY CHANGE POINT DETECTION
# the number of days from the start of the data frame, you want to look at
# NOTE: we added this because for a large number of observations, the calculation can become quite slow
days = 100

# extract the signal, i.e. values of energy consumption
signal = df_smd['Value'].values[:96*days]

# define the number of break points to be determined
n_bkps = 1

# try out different algorithms
# algo = rpt.Dynp(model='l2').fit(signal)
# algo = rpt.Dynp(model="rank").fit(signal)
algo = rpt.Binseg(model='l2').fit(signal)

# determine the break points
bkps = algo.predict(n_bkps=n_bkps)

# get the timestamps of the change points
bkps_timestamps = [df_smd.index[e] for e in bkps]
for idx, e in enumerate(bkps_timestamps):
    print('Changepoint {} at: {}'.format(idx+1, e))


# VISUALIZE RESULTS
# show results as plot
fig, ax = rpt.display(signal, bkps, figsize=(17, 6))

# as the original plot does not show the timestamps, let's add them
xticks = ax[0].get_xticks()
xtick_labels = df_smd.iloc[xticks].index.strftime('%Y-%m-%d').values
ax[0].set_xticks(xticks)
ax[0].set_xticklabels(xtick_labels, fontsize=14, rotation=45)
ax[0].set_xlim(0, 96*days+1)
ax[0].set_xlabel('Time', fontsize=16, fontweight='bold', labelpad=10)

# adjust y-axis
ax[0].set_yticks(ax[0].get_yticks())
ax[0].set_yticklabels(ax[0].get_yticklabels(), fontsize=14)
ax[0].set_ylabel('Energy [kWh]', fontsize=16, fontweight='bold', labelpad=10)
ax[0].set_ylim(0, np.max(signal))

plt.tight_layout()
plt.show()

# ----------------------------
# ANOMALY DETECTION WITH ROLLING MEAN
# ----------------------------

# do this when wanting to see the whole time series
df_sub = df_smd.copy()

# apply sliding window with rolling mean
window_days = 7
prominence = 0.2

df_sub['rolling_mean'] = df_sub['Value'].rolling(int(window_days*96)).mean()
vals = df_sub['rolling_mean'].values

# find peaks
anomaly_indices = find_peaks(vals, prominence=prominence)[0]
anomaly_timestamps = df_sub.iloc[anomaly_indices].index.values
anomaly_values = df_sub.iloc[anomaly_indices]['Value'].values
print('Number of anomalies found: {}'.format(len(anomaly_indices)))

# VISUALIZE RESULTS
# create figure
fig, ax = plt.subplots(2, 1, figsize=(12,8), sharex=True)

# plot the original signal
ax[0].plot(df_sub.index.values, df_sub['Value'].values, alpha=0.5)
ax[0].set_title('Original Smart Meter Data')
for e in anomaly_timestamps:
    ax[0].axvline(x=e, color='red')
ax[0].grid(alpha=0.3)
ax[0].set_xlim(df_sub.index.min(), df_sub.index.max())

# plot the anomaly scores
ax[1].plot(df_sub.index.values, vals, color='black', alpha=0.5)
ax[1].set_title('Rolling Mean (Window Length in Days: {})'.format(window_days))
for e in anomaly_timestamps:
    ax[1].axvline(x=e, color='red')
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ----------------------------
# Anomaly Detection with Symbolic Aggregate ApproXimation (SAX)
# ----------------------------

# select the smart meter data values
days = 7
np_vals = df_smd['Value'].values[:96*days]

# set parameters
win_size = 8
paa_size = 4
alphabet_size = 3
nr_strategy = 'exact'
z_threshold = 0.01

# apply SAX
sax = sax_via_window(np_vals, win_size=win_size, paa_size=paa_size, alphabet_size=alphabet_size, nr_strategy=nr_strategy, z_threshold=z_threshold)
# the method returns a dictionary with words as keys and lists as items, where the elements in the list represent positions on time series

# get number of occurences of each word
sax_statistics = sax.copy()
for k in sax.keys():
  sax_statistics[k] = len(sax_statistics[k])

# plot a histogram to show regularity of occurences
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(list(sax_statistics.keys()), sax_statistics.values())
ax.tick_params(axis='x', which='major', labelsize=14, labelrotation=90, width=1.5)
ax.grid(alpha=0.3)
plt.show()

#------------------
# Anomaly Detection - Discords & Motifs
# ------------------

# select the smart meter data values
days = 20
np_vals = df_smd.iloc[:96*days]['Value'].values
np_timestamps = df_smd.iloc[:96*days].index.values

# set parameters
win_size = 24
paa_size = 4
alphabet_size = 3
nr_strategy = 'exact'
num_discords = 2
np.int = int 

# find discords
discords = find_discords_hotsax(np_vals, win_size=win_size, a_size=alphabet_size, paa_size=paa_size, num_discords=num_discords)
# method returns a list of sequences where the first element of each sequence refers to the start index of the discord

# get indices of values referring to discords discords
indices = [(e[0], e[0]+win_size+1) for e in discords]

# VISUALIZE
# create figure
fig, ax = plt.subplots(figsize=(12,4))

# plot motifs
ax.plot(np_timestamps, np_vals, color='blue', label='Motifs')

# mark discords
for start, stop in indices:
  ax.axvspan(np_timestamps[start], np_timestamps[stop+1], color='red', alpha=0.3)

# ax.legend(fontsize=14)
ax.xaxis.set_tick_params(rotation=45)
ax.set_xlabel('Time', fontsize=14, fontweight='bold')
ax.set_ylabel('Energy (kWh)', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
plt.show()



# ---------------------------
# Extraction of Energy Signatures through Regression
# ---------------------------

# STEP 1: OUTLIER ELIMINATION
# downsample the energy data to daily resolution
df_resampled = df_smd.resample('1D').mean()

# combine daily energy data with daily temperature data
df_combined = merge_smd_with_weather(df_resampled, df_weather_daily, hourly=False)
df_combined = df_combined[['Value', 'daily_avgtemp']].dropna()

# extract the energy and temperature readings
np_energy = df_combined['Value'].values
np_temp = df_combined['daily_avgtemp'].values

# detect outliers
y_pred = LocalOutlierFactor(n_neighbors=5, contamination=0.01).fit_predict(np.vstack((np_temp, np_energy)).T)

# NOTE: now y_pred is a vector referring to the indices of np_energy and np_temp
# NOTE: an outlier is marked with a value of -1 and an inlier with a value of 1
# let's replace these by boolean values and assign them to the pandas data frame
y_pred[y_pred==1] = False
y_pred[y_pred==-1] = True
df_combined['Outlier'] = y_pred.astype(bool)

# VISUALIZE STEP 1: OUTLIER ELIMINATION

fig, ax = plt.subplots(figsize=(12, 5))
ax.scatter(df_combined[df_combined['Outlier']==False]['daily_avgtemp'], df_combined[df_combined['Outlier']==False]['Value'], color='blue', alpha=0.3)
ax.scatter(df_combined[df_combined['Outlier']==True]['daily_avgtemp'], df_combined[df_combined['Outlier']==True]['Value'], color='red')
ax.set_xlabel('Outside Air temperature [\u00B0C]', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean Daily Energy (kWh)', fontsize=14, fontweight='bold')
fig.suptitle('Step 1: Scatter Plot and Outlier Detection', fontsize=16)
plt.show()

# STEP 2: FIT NON-LINEAR MODEL

# now use only the non-outlier points
np_energy = df_combined[df_combined['Outlier'] == False]['Value'].values.reshape(-1,1)
np_temp = df_combined[df_combined['Outlier'] == False]['daily_avgtemp'].values.reshape(-1,1)

# normalize energy values
scaler = StandardScaler().fit(np_energy)
np_energy = scaler.transform(np_energy).reshape(-1, 1)

# define a grid searach to find the best parameters
svr = GridSearchCV(SVR(kernel='rbf', epsilon=.3), cv=5, param_grid={"C": [10e0, 10e1], "gamma": np.logspace(-2, -2, 8)})

# perform the grid search and non-linear fit
svr.fit(np_temp, np_energy.ravel())

# choose best model from grid search and get corresponding score
model = svr.best_estimator_
score = r2_score(np_temp, svr.predict(np_energy))

# sample the energy signature between minimum and maximum observed temperature in 0.5 steps
x_hat = np.arange(np.floor(np_temp.min()), np.ceil(np_temp.max()), .5).reshape(-1, 1)

# create the energy signature profile by predicting for each
df_energy_signature = pd.DataFrame(np.transpose([x_hat.ravel(), model.predict(x_hat)]),columns=['Temperature', 'Usage_hat'])

# VISUALIZE STEP 2: FIT NON-LINEAR MODEL

plt.figure(figsize=(12,5))
plt.plot(np_temp, np_energy, 'o', color='blue', alpha=0.3)
plt.plot(x_hat, df_energy_signature['Usage_hat'], '-o', color='orange')
plt.ylabel('Normalized Energy Consumption', fontsize=14, fontweight='bold')
plt.xlabel('Outside Air temperature [\u00B0C]', fontsize=14, fontweight='bold')
plt.title('Step 2: Fit Non-Linear Model (Score: {})'.format(np.round(score, 2)), fontsize=16)
plt.show()

# ---------------------
# Extraction of Average Daily Profiles
# ---------------------

# Define Helper Methods
def calculate_average_day_profile(df):
    '''
        Calculates an average day profile (i.e. the mean consumption of every time of the day).
        Args:
            df: data frame to be analyzed
        Returns:
            data frame with average day profile
    '''
    # copy data frame such that it is not affected by changes
    df = df.copy()
    # add a columns about the time information
    df['time'] = df.index.tz_convert('UTC').time
    df = df.groupby(by='time')['Value'].mean().reset_index()
    df.sort_values(by='time', inplace=True)
    df.reset_index(inplace=True)
    df = df[['time', 'Value']]
    return df

# Apply Calculation
# create copy with additional columns (as learned in a previous section)
df_copy = add_descriptive_columns(df_smd, basic=True, seasons=True, weekday=False, daytime=False)

# select only summer days
df_copy = df_copy[df_copy['summer']]

# calculate the average day profile
df_profile = calculate_average_day_profile(df_copy)

#Visualize
# create figure
fig, ax = plt.subplots(figsize=(12, 4))

# plot the average day profile
ax.plot(df_profile.index.values, df_profile['Value'].values, color='blue', linewidth=4)

# plot some individual daily profiles as examples
for date in df_copy['date'].unique()[50:100]:
  df_sub = df_copy.loc[df_copy['date'] == date].copy()
  df_sub.sort_values(by='time_utc', inplace=True)
  df_sub.reset_index(inplace=True)
  ax.plot(df_sub.index.values, df_sub['Value'].values, color='black', alpha=0.05)

# set xlabels
xticks = range(0, 96, 8)
xlabels = df_profile.iloc[xticks]['time'].values
ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, rotation=45)

# additional formatting
ax.set_xlim(0, 96)
ax.set_xlabel('Time of Day', fontsize=14, fontweight='bold')
ax.set_ylabel('Energy (kWh)', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
plt.title('Average Summer Day Profile', fontsize=16)
plt.show()

# ---------------------
# Clustering Algorithms for Average Daily Load Profiles
# ---------------------

# extract the data and scale / normalized the profiles
np_scaled = StandardScaler().fit_transform(df_profiles.values)

# define the number of clusters, fit the model to the scaled profiles and predict
n_clusters = 8
kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
np_preds = kmeans.fit_predict(np_scaled)

# create the figure
fig, ax = plt.subplots(int(math.ceil(n_clusters/2)), 2, figsize=(8, 8))
ax = ax.flatten()

# to visualize the clusters, loop over the clusters (i.e. unique labels of predictions)
for idx in np.unique(np_preds):

  # get the indices of the elements (rows) that belong to the same cluster
  indices = np.where(np_preds == idx)[0]

  # use the indices to get the relevant profiles
  np_profs = np_scaled[indices, :].T

  # plot all profiles of a cluster and their mean profile
  ax[idx].plot(np_profs, color='blue', alpha=0.2, linewidth=0.5)
  ax[idx].plot(np.mean(np_profs, axis=1), color='black', linewidth=2)

  # adjust additional formatting
  ax[idx].set_ylabel('Normalized Energy')
  ax[idx].set_xlabel('Time of Day')
  ax[idx].set_xticks(ax[idx].get_xticks())
  ax[idx].set_xticklabels(['{:02d}:{:02d}'.format(int(e/4), int(e%4)) for e in ax[idx].get_xticks()])
  ax[idx].set_title('Cluster {} - Observations: {}'.format(idx, len(indices)))
  ax[idx].set_xlim(0, 96)

# show
plt.tight_layout()
plt.show()