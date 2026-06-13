import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

nb = nbf.v4.new_notebook()

code_cells = [
    """import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import os
import matplotlib.pyplot as plt

os.makedirs('../data', exist_ok=True)
os.makedirs('../models', exist_ok=True)""",
    
    """# Generate Synthetic Historical Data
np.random.seed(42)
dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='D')
districts = ['Puri', 'Jagatsinghpur']

data = []
for district in districts:
    pop_density = 450 if district == 'Puri' else 400
    vuln_idx = 0.8 if district == 'Puri' else 0.85
    
    rainfall = np.random.lognormal(mean=0, sigma=1, size=len(dates)) * 5 
    monsoon_mask = dates.month.isin([6, 7, 8, 9])
    rainfall[monsoon_mask] += np.random.exponential(scale=20, size=monsoon_mask.sum())
    
    cyclone_days = np.random.choice(len(dates), size=5, replace=False)
    rainfall[cyclone_days] += np.random.uniform(100, 250, size=5)
    
    df_dist = pd.DataFrame({'Date': dates, 'District': district, 'Rainfall_mm': rainfall})
    df_dist['Population_Density'] = pop_density
    df_dist['Vulnerability_Index'] = vuln_idx
    
    df_dist['Rainfall_Lag_1'] = df_dist['Rainfall_mm'].shift(1).fillna(0)
    df_dist['Rainfall_Lag_3'] = df_dist['Rainfall_mm'].shift(3).fillna(0)
    df_dist['Rainfall_Roll_7'] = df_dist['Rainfall_mm'].rolling(window=7, min_periods=1).mean()
    
    demand = ((df_dist['Rainfall_mm'] * 0.5) + (df_dist['Rainfall_Roll_7'] * 1.5)) * (pop_density / 100) * vuln_idx
    demand = np.where(df_dist['Rainfall_Roll_7'] < 10, 0, demand)
    demand = np.where(df_dist['Rainfall_Roll_7'] > 50, demand * 2, demand)
    
    demand += np.random.normal(0, 10, size=len(demand))
    demand = np.clip(demand, 0, None) 
    df_dist['Relief_Kits_Needed'] = demand.astype(int)
    
    data.append(df_dist)

df = pd.concat(data, ignore_index=True)
df.to_csv('../data/historical_flood_data.csv', index=False)
df.head()""",
    
    """# Prepare Data for Modeling
features = ['Rainfall_mm', 'Population_Density', 'Vulnerability_Index', 'Rainfall_Lag_1', 'Rainfall_Lag_3', 'Rainfall_Roll_7']
target = 'Relief_Kits_Needed'

X = df[features]
y = df[target]

# Train Test Split (Chronological)
train_mask = df['Date'] < '2023-01-01'
test_mask = df['Date'] >= '2023-01-01'

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]""",
    
    """# Train LightGBM Model
model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

# Save Model
joblib.dump(model, '../models/lgbm_model.pkl')""",
    
    """# Evaluate Model on 2023 Hold-out Set
preds = model.predict(X_test)

mask_nonzero = y_test > 10
if mask_nonzero.sum() > 0:
    mae = mean_absolute_error(y_test[mask_nonzero], preds[mask_nonzero])
    rmse = np.sqrt(mean_squared_error(y_test[mask_nonzero], preds[mask_nonzero]))
    mape = mean_absolute_percentage_error(y_test[mask_nonzero], preds[mask_nonzero])
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2%}")
else:
    print("Not enough non-zero target instances.")

# Plot actual vs predicted for a subset
plt.figure(figsize=(15, 5))
subset_len = 100
plt.plot(y_test.values[:subset_len], label='Actual', marker='o')
plt.plot(preds[:subset_len], label='Predicted', marker='x')
plt.legend()
plt.title('Actual vs Predicted Relief Kits Needed (100 days sample)')
plt.show()"""
]

for code in code_cells:
    nb.cells.append(nbf.v4.new_code_cell(code))

with open('notebooks/01_model_training.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook generated at notebooks/01_model_training.ipynb")
