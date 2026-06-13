# Resource Allocation Playbook: Flood Relief Operations

## Overview
This playbook guides NGO Operations Managers on how to use the **Predictive Analytics for Relief Resource Allocation** dashboard to make pre-positioning decisions for flood-relief kits in Coastal Odisha (Puri & Jagatsinghpur).

## 1. When to Use the Dashboard
- **Routine Checks:** Review the 7-day forecast every Monday morning during the monsoon season (June-September).
- **Early Warnings:** Immediately upon receiving an IMD (Indian Meteorological Department) "Heavy Rainfall" or "Cyclone" alert for coastal districts.

## 2. Using the Dashboard
1. **Access the App:** Open the Streamlit dashboard URL.
2. **Select District:** Choose the district you are planning operations for (e.g., Puri).
3. **Set Horizon:** Adjust the "Forecast Horizon" slider. 
   - *Default to 14 days* for standard planning.
   - *Use 7 days* for immediate action during active alerts.
4. **Input Weather Assumptions:**
   - Enter the expected average daily rainfall (in mm) based on current IMD forecasts.
   - Check the "Cyclone Warning Active?" box if a severe event is predicted within the forecast window.
5. **Generate:** Click "Generate Forecast".

## 3. Interpreting the Output & Taking Action

### Metric: "Total Kits Needed"
This is the cumulative demand over your selected time horizon.
- **Action:** Compare this number against your current warehouse inventory. If the predicted need exceeds your inventory by >20%, initiate procurement or request inter-district transfers immediately.

### Metric: "Peak Demand Day"
The specific date when the highest number of kits will be required.
- **Action:** Schedule your major logistical movements (truck dispatches, volunteer mobilization) to arrive **at least 48 hours before** this peak day. Pre-positioning saves lives and reduces transport costs by avoiding flooded, impassable roads.

### Map Visualization
The map indicates the scale of the impending crisis in the selected district.
- **Action:** Use this visualization in stakeholder meetings (with local government or donor agencies) to quickly communicate the severity of the expected event and justify funding or resource requests.

## 4. Understanding Uncertainty
- **Models are guides, not crystal balls.** The model assumes historical relationships between rainfall and need remain constant.
- **Safety Stock:** Always maintain a 15% buffer above the predicted "Total Kits Needed" to account for localized extreme downpours that the model might underestimate.

## 5. Contact / Support
If you suspect the dashboard is malfunctioning or if real-world ground reports drastically conflict with the forecast, contact the Data Operations team immediately at `dataops@ngo-example.org`.
