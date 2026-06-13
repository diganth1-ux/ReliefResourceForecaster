import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import os

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("Generating synthetic historical data...")
np.random.seed(42)
dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='D')
districts = ['Puri', 'Jagatsinghpur']

data = []
for district in districts:
    # Base characteristics
    pop_density = 450 if district == 'Puri' else 400
    vuln_idx = 0.8 if district == 'Puri' else 0.85
    
    # Generate daily data
    rainfall = np.random.lognormal(mean=0, sigma=1, size=len(dates)) * 5 # Normal days
    # Add monsoon spikes (June-Sept)
    monsoon_mask = dates.month.isin([6, 7, 8, 9])
    rainfall[monsoon_mask] += np.random.exponential(scale=20, size=monsoon_mask.sum())
    
    # Extreme events (cyclones) - random spikes
    cyclone_days = np.random.choice(len(dates), size=5, replace=False)
    rainfall[cyclone_days] += np.random.uniform(100, 250, size=5)
    
    df_dist = pd.DataFrame({'Date': dates, 'District': district, 'Rainfall_mm': rainfall})
    df_dist['Population_Density'] = pop_density
    df_dist['Vulnerability_Index'] = vuln_idx
    
    # Feature Engineering (Lags and Rolling)
    df_dist['Rainfall_Lag_1'] = df_dist['Rainfall_mm'].shift(1).fillna(0)
    df_dist['Rainfall_Lag_3'] = df_dist['Rainfall_mm'].shift(3).fillna(0)
    df_dist['Rainfall_Roll_7'] = df_dist['Rainfall_mm'].rolling(window=7, min_periods=1).mean()
    
    # Simulated Target Variable: Relief_Kits_Needed
    # Demand is high when heavy rain happens and rolling rain is high
    demand = (
        (df_dist['Rainfall_mm'] * 0.5) +
        (df_dist['Rainfall_Roll_7'] * 1.5)
    ) * (pop_density / 100) * vuln_idx
    
    # Non-linear threshold: minor rain causes no demand, extreme rain causes massive demand
    demand = np.where(df_dist['Rainfall_Roll_7'] < 10, 0, demand)
    demand = np.where(df_dist['Rainfall_Roll_7'] > 50, demand * 2, demand)
    
    # Add noise
    demand += np.random.normal(0, 10, size=len(demand))
    demand = np.clip(demand, 0, None) # No negative demand
    df_dist['Relief_Kits_Needed'] = demand.astype(int)
    
    data.append(df_dist)

df = pd.concat(data, ignore_index=True)
df.to_csv('data/historical_flood_data.csv', index=False)
print("Data saved to data/historical_flood_data.csv")

print("Training Model...")
# Prepare for modelling
features = ['Rainfall_mm', 'Population_Density', 'Vulnerability_Index', 'Rainfall_Lag_1', 'Rainfall_Lag_3', 'Rainfall_Roll_7']
target = 'Relief_Kits_Needed'

X = df[features]
y = df[target]

# Train Test Split (Chronological to simulate forecasting)
train_mask = df['Date'] < '2023-01-01'
test_mask = df['Date'] >= '2023-01-01'

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

# Model
model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

# Evaluation
preds = model.predict(X_test)
# Only calculate metrics where demand is significant to avoid div by zero in MAPE
mask_nonzero = y_test > 10
if mask_nonzero.sum() > 0:
    mae = mean_absolute_error(y_test[mask_nonzero], preds[mask_nonzero])
    rmse = np.sqrt(mean_squared_error(y_test[mask_nonzero], preds[mask_nonzero]))
    mape = mean_absolute_percentage_error(y_test[mask_nonzero], preds[mask_nonzero])
    print(f"Model Metrics on Hold-Out (2023 Data):")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2%}")
else:
    print("Not enough non-zero target instances for realistic metrics calculation.")

# Save model
joblib.dump(model, 'models/lgbm_model.pkl')
print("Model saved to models/lgbm_model.pkl")

# Generate mock geographic data for the dashboard
geo_data = pd.DataFrame({
    'District': ['Puri', 'Jagatsinghpur'],
    'Latitude': [19.8133, 20.2644],
    'Longitude': [85.8315, 86.1683]
})
geo_data.to_csv('data/district_coords.csv', index=False)
