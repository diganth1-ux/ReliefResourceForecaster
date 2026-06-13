# Predictive Analytics for Resource Allocation in Disaster Operations

This project provides a machine learning model and interactive dashboard to forecast the demand for flood-relief kits in coastal Odisha districts (Puri and Jagatsinghpur).

## Project Structure
- `train_pipeline.py`: Generates synthetic historical data (rainfall, population density) and trains a LightGBM regressor to predict relief kit demand.
- `app.py`: A Streamlit dashboard for non-technical users to interact with the model and view forecasts.
- `resource_allocation_playbook.md`: A 1-page guide on operationalizing the forecasts.
- `create_notebook.py`: Script to generate the reproducible Jupyter notebook (`notebooks/01_model_training.ipynb`).

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Data and Train Model:**
   ```bash
   python train_pipeline.py
   ```
   This will create the `data/` and `models/` directories, populate them with the synthetic historical dataset, and save the trained LightGBM model. It will also print the accuracy metrics (MAE, RMSE, MAPE) on the hold-out set (2023 data).

3. **Generate the Notebook (Optional but required for submission):**
   ```bash
   python create_notebook.py
   ```
   This generates `notebooks/01_model_training.ipynb` which contains the same logic as `train_pipeline.py` but in a reproducible notebook format.

4. **Run the Dashboard:**
   ```bash
   streamlit run app.py
   ```
   The dashboard should load in your browser within 5 seconds.

## Use Case Addressed
**Flood-relief kit demand in coastal Odisha (Puri and Jagatsinghpur).**
The model ingests simulated rainfall (as a proxy for IMD data), population density, and vulnerability indices to forecast kit requirements over a 7-30 day horizon. This allows NGOs to pre-position supplies before roads become impassable.
