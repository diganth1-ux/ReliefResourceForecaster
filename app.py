import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Relief Resource Forecaster", layout="wide")

# Load assets
@st.cache_resource
def load_model():
    return joblib.load('models/lgbm_model.pkl')

@st.cache_data
def load_coords():
    return pd.read_csv('data/district_coords.csv')

try:
    model = load_model()
    coords = load_coords()
except Exception as e:
    st.error(f"Failed to load model or data. Please ensure you have run train_pipeline.py first.\n{e}")
    st.stop()

st.title("🚨 Predictive Analytics for Relief Resource Allocation")
st.markdown("Forecast demand for **Flood-Relief Kits** in Coastal Odisha over the next 7-30 days based on meteorological and demographic data.")

col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Forecast Parameters")
    district = st.selectbox("Select District", ["Puri", "Jagatsinghpur"])
    horizon = st.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14)
    
    st.markdown("### Simulated Weather Inputs")
    st.markdown("*(In a live environment, these are fetched from the IMD API)*")
    avg_rainfall = st.number_input("Expected Avg Daily Rainfall (mm)", min_value=0.0, value=25.0)
    extreme_event = st.checkbox("Cyclone Warning Active?")
    
    if st.button("Generate Forecast"):
        with st.spinner("Running LightGBM inference..."):
            # Generate synthetic future data based on inputs
            future_dates = [datetime.today() + timedelta(days=i) for i in range(horizon)]
            pop_density = 450 if district == 'Puri' else 400
            vuln_idx = 0.8 if district == 'Puri' else 0.85
            
            # Simulated rainfall based on inputs
            base_rain = np.random.normal(avg_rainfall, avg_rainfall*0.2, horizon)
            if extreme_event:
                base_rain[horizon // 2] += 150  # Inject a massive spike
            base_rain = np.clip(base_rain, 0, None)
            
            df_future = pd.DataFrame({'Date': future_dates, 'Rainfall_mm': base_rain})
            df_future['Population_Density'] = pop_density
            df_future['Vulnerability_Index'] = vuln_idx
            
            # Simple feature engineering (using assumptions for rolling)
            df_future['Rainfall_Lag_1'] = df_future['Rainfall_mm'].shift(1).fillna(avg_rainfall)
            df_future['Rainfall_Lag_3'] = df_future['Rainfall_mm'].shift(3).fillna(avg_rainfall)
            df_future['Rainfall_Roll_7'] = df_future['Rainfall_mm'].rolling(window=7, min_periods=1).mean()
            
            features = ['Rainfall_mm', 'Population_Density', 'Vulnerability_Index', 'Rainfall_Lag_1', 'Rainfall_Lag_3', 'Rainfall_Roll_7']
            
            # Predict
            predictions = model.predict(df_future[features])
            df_future['Predicted_Kits_Needed'] = np.clip(predictions, 0, None).astype(int)
            
            st.session_state['forecast_data'] = df_future
            st.session_state['selected_district'] = district

with col2:
    if 'forecast_data' in st.session_state:
        df_forecast = st.session_state['forecast_data']
        dist = st.session_state['selected_district']
        
        total_kits = df_forecast['Predicted_Kits_Needed'].sum()
        peak_day = df_forecast.loc[df_forecast['Predicted_Kits_Needed'].idxmax(), 'Date']
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Kits Needed", f"{total_kits:,}")
        m2.metric("Peak Demand Day", peak_day.strftime('%Y-%m-%d'))
        m3.metric("Max Kits/Day", f"{df_forecast['Predicted_Kits_Needed'].max():,}")
        
        # Plot Time Series
        fig = px.line(df_forecast, x='Date', y='Predicted_Kits_Needed', 
                      title=f"Forecasted Relief Kit Demand for {dist}",
                      markers=True, line_shape="spline")
        # Add bar chart for rainfall on secondary axis (approximate visual)
        fig.add_trace(go.Bar(x=df_forecast['Date'], y=df_forecast['Rainfall_mm'], name='Rainfall (mm)', opacity=0.3, yaxis='y2'))
        fig.update_layout(yaxis2=dict(title='Rainfall (mm)', overlaying='y', side='right'))
        st.plotly_chart(fig, use_container_width=True)
        
        # Map Visualization
        st.subheader("Geospatial Overview")
        dist_coords = coords[coords['District'] == dist].iloc[0]
        m = folium.Map(location=[dist_coords['Latitude'], dist_coords['Longitude']], zoom_start=9)
        
        # Circle marker scaling with total demand
        radius = min(max(total_kits / 500, 10), 50)
        folium.CircleMarker(
            location=[dist_coords['Latitude'], dist_coords['Longitude']],
            radius=radius,
            popup=f"Total Kits: {total_kits}",
            color="red",
            fill=True,
            fill_color="red"
        ).add_to(m)
        
        st_folium(m, height=300, width=800)
    else:
        st.info("Configure parameters and click 'Generate Forecast' to see predictions.")
