import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import os
import warnings
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore') # Ignore convergence warnings for ARIMA

print('\n--- Running arima_model_compute.py ---\n')

# 1. Load project_market_data.csv
try:
    df_market_data = pd.read_csv('project_market_data.csv', index_col='Date', parse_dates=True)
    print('Successfully loaded project_market_data.csv')
except FileNotFoundError:
    print('Error: project_market_data.csv not found. Please ensure get_data.py was run successfully.')
    exit()

# 2. Select 'BTC-USD' for time series modeling
asset_name = 'BTC-USD'
if asset_name not in df_market_data.columns:
    print("Error: '{0}' column not found in data. Available columns: {1}".format(asset_name, df_market_data.columns.tolist()))
    exit()

series = df_market_data[asset_name].copy()
print("Selected asset: {0}".format(asset_name))

# Define train and test sets for rolling forecast
train_size = int(len(series) * 0.8)
train_data, test_data = series[0:train_size], series[train_size:]

# ARIMA order (p, d, q) - common starting point, often (5,1,0) for financial data
# d=1 for differencing to achieve stationarity
arima_order = (5,1,0)

history = [x for x in train_data]
predictions = list()
lower_bounds = list()
upper_bounds = list()

print("Starting rolling forecast for {0} with ARIMA {1}...".format(asset_name, arima_order))
print("Train size: {0}, Test size: {1}".format(len(train_data), len(test_data)))

# 3. Implement a rolling forecast using ARIMA
for t in range(len(test_data)):
    try:
        model = ARIMA(history, order=arima_order)
        model_fit = model.fit()

        forecast_result = model_fit.get_forecast(steps=1)
        yhat = forecast_result.predicted_mean[0]
        conf_int = forecast_result.conf_int(alpha=0.05)[0] # Get 95% confidence interval

        predictions.append(yhat)
        lower_bounds.append(conf_int[0])
        upper_bounds.append(conf_int[1])

        obs = test_data[t]
        history.append(obs) # Add actual observation to history for next prediction
        if (t + 1) % 100 == 0 or t == len(test_data) - 1:
            print("  Predicted {0}/{1}: {2:.2f}, Actual: {3:.2f}".format(t+1, len(test_data), yhat, obs))
    except Exception as e:
        print("  Error during ARIMA prediction at step {0}: {1}".format(t+1, e))
        # If an error occurs, append NaN or the last known good prediction
        predictions.append(predictions[-1] if predictions else history[-1])
        lower_bounds.append(np.nan) # Append NaN for bounds if error
        upper_bounds.append(np.nan)
        history.append(test_data[t])

print('Rolling forecast completed.')

# Convert predictions and confidence intervals to pandas Series for easy handling
predictions_series = pd.Series(predictions, index=test_data.index)
lower_bounds_series = pd.Series(lower_bounds, index=test_data.index)
upper_bounds_series = pd.Series(upper_bounds, index=test_data.index)

# Calculate performance metrics, handling potential NaNs
# Only compare non-NaN predictions with corresponding actual values
valid_predictions = predictions_series.dropna()
valid_test_data = test_data.loc[valid_predictions.index]

mae = mean_absolute_error(valid_test_data, valid_predictions)
rmse = np.sqrt(mean_squared_error(valid_test_data, valid_predictions))

# Directional Accuracy
actual_changes = test_data.diff().dropna()
predicted_changes = predictions_series.diff().dropna()

# Ensure alignment for directional accuracy calculation
common_index = actual_changes.index.intersection(predicted_changes.index)
actual_changes_aligned = actual_changes.loc[common_index]
predicted_changes_aligned = predicted_changes.loc[common_index]

# Handle cases where aligned changes might be empty if all predictions failed
if not actual_changes_aligned.empty and not predicted_changes_aligned.empty:
    direction_correct = (np.sign(actual_changes_aligned) == np.sign(predicted_changes_aligned)).mean() * 100
else:
    direction_correct = np.nan # Or 0, depending on desired behavior for no valid predictions

print('\n--- ARIMA Model Performance Metrics ---\n')
print('Mean Absolute Error (MAE): {0:.2f}'.format(mae))
print('Root Mean Squared Error (RMSE): {0:.2f}'.format(rmse))
print('Directional Accuracy: {0:.2f}%'.format(direction_correct))
print('---------------------------------------\n')

# 4. Save the forecast results to arima_prediction_results.csv
prediction_df = pd.DataFrame({'Actual': test_data, 'Predicted': predictions_series, 'Lower_Bound': lower_bounds_series, 'Upper_Bound': upper_bounds_series})
prediction_df.to_csv('arima_prediction_results.csv')
print('Forecast results saved to arima_prediction_results.csv')

# 5. Generates a plot comparing actual vs. predicted values with confidence intervals
plt.figure(figsize=(14, 7))

# Filter for last 100 days for plotting
plot_test_data = test_data.iloc[-100:]
plot_predictions_series = predictions_series.iloc[-100:]
plot_lower_bounds_series = lower_bounds_series.iloc[-100:]
plot_upper_bounds_series = upper_bounds_series.iloc[-100:]

# Calculate deviations from predicted values
deviation_actual = plot_test_data - plot_predictions_series
deviation_lower_bound = plot_lower_bounds_series - plot_predictions_series
deviation_upper_bound = plot_upper_bounds_series - plot_predictions_series

# Plotting actual deviations vs. predicted values (baseline at 0)
plt.plot(deviation_actual.index, deviation_actual, label='Actual Deviation', color='blue', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', label='Predicted (Baseline)')

# Fill between confidence intervals for deviations
plt.fill_between(
    deviation_actual.index,
    deviation_lower_bound,
    deviation_upper_bound,
    color='red', alpha=0.1,
    label='95% Prediction Interval (Deviation)'
)

# Using .format() for the title string to avoid f-string parsing issues
plt.title(
    "Price Prediction Deviation for {0} (Last 100 Days)\n(MAE: {1:.2f}, RMSE: {2:.2f}, Dir. Acc.: {3:.2f}%) ".format(
        asset_name, mae, rmse, direction_correct
    )
)
plt.xlabel('Date')
plt.ylabel('Deviation from Predicted Price') # Updated Y-axis label
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('{0}_ARIMA_Deviation_Prediction.png'.format(asset_name)) # Updated filename
plt.show()
print('Plot saved as {0}_ARIMA_Deviation_Prediction.png'.format(asset_name))
