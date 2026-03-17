import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import time
from datetime import datetime, timedelta
import random

# Page config
st.set_page_config(
    page_title="Fraud Detection Monitor",
    page_icon="🛡️",
    layout="wide"
)

# API endpoint
API_URL = "http://localhost:8000"

# Title
st.title("🛡️ Fraud Detection System - Real-time Monitor")
st.markdown("Monitor fraud predictions and system performance in real-time")

# Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    refresh_interval = st.slider("Refresh interval (seconds)", 1, 10, 3)
    
    st.divider()
    st.header("🧪 Test Transaction")
    
    # Test transaction form
    with st.form("test_transaction"):
        amount = st.number_input("Amount ($)", min_value=0.01, value=100.0, step=10.0)
        merchant = st.selectbox(
            "Merchant Category",
            ['retail', 'grocery', 'restaurant', 'travel', 'entertainment', 'utilities']
        )
        online = st.checkbox("Online Order")
        distance = st.number_input("Distance from home (miles)", 0.0, 1000.0, 10.0, step=5.0)
        used_chip = st.checkbox("Used Chip")
        used_pin = st.checkbox("Used PIN")
        
        submitted = st.form_submit_button("🚀 Test Transaction")
        
        if submitted:
            # Create test transaction
            test_txn = {
                "transaction_id": f"TEST_{int(time.time())}",
                "timestamp": datetime.now().isoformat(),
                "customer_id": f"CUST_{random.randint(1000, 9999)}",
                "merchant_id": f"MERCH_{random.randint(100, 999)}",
                "merchant_category": merchant,
                "customer_type": "regular",
                "amount": amount,
                "distance_from_home": distance,
                "distance_from_last_transaction": random.uniform(0, 50),
                "ratio_to_median_purchase_price": round(random.uniform(0.5, 2.0), 2),
                "repeat_retailer": random.choice([0, 1]),
                "used_chip": 1 if used_chip else 0,
                "used_pin_number": 1 if used_pin else 0,
                "online_order": 1 if online else 0
            }
            
            try:
                with st.spinner("Analyzing transaction..."):
                    response = requests.post(f"{API_URL}/predict", json=test_txn, timeout=5)
                if response.status_code == 200:
                    st.session_state['last_prediction'] = response.json()
                    st.success("✅ Transaction analyzed!")
                else:
                    st.error(f"❌ API Error: {response.status_code}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Make sure the backend is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# Check API connection
try:
    health = requests.get(f"{API_URL}/health", timeout=2)
    api_connected = health.status_code == 200
    if api_connected:
        health_data = health.json()
except:
    api_connected = False
    health_data = {"model_loaded": False}

# Top metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    if api_connected:
        st.metric("API Status", "✅ Online", help="API is reachable")
    else:
        st.metric("API Status", "❌ Offline", help="Cannot connect to API")

with col2:
    if api_connected and health_data.get('model_loaded', False):
        st.metric("Model", "✅ Loaded", help="Model is loaded and ready")
    else:
        st.metric("Model", "❌ Not Loaded", help="Model not loaded - run train.py first")

with col3:
    if api_connected:
        try:
            model_info = requests.get(f"{API_URL}/model/info", timeout=2).json()
            st.metric("Features", model_info.get('n_features', 'N/A'))
        except:
            st.metric("Features", "N/A")
    else:
        st.metric("Features", "N/A")

with col4:
    if api_connected:
        st.metric("Last Check", datetime.now().strftime("%H:%M:%S"))
    else:
        st.metric("Last Check", "N/A")

# Show last prediction if available
if 'last_prediction' in st.session_state:
    st.divider()
    st.subheader("📊 Last Test Transaction Result")
    
    pred = st.session_state['last_prediction']
    
    cols = st.columns(5)
    with cols[0]:
        st.metric("Transaction ID", pred['transaction_id'])
    with cols[1]:
        fraud_text = "🚨 FRAUD" if pred['is_fraud'] else "✅ NORMAL"
        fraud_color = "inverse" if pred['is_fraud'] else "off"
        st.metric("Result", fraud_text)
    with cols[2]:
        st.metric("Probability", f"{pred['fraud_probability']:.1%}")
    with cols[3]:
        risk_color = {
            "HIGH": "🔴",
            "MEDIUM": "🟡",
            "LOW": "🟢"
        }.get(pred['risk_level'], "⚪")
        st.metric("Risk Level", f"{risk_color} {pred['risk_level']}")
    with cols[4]:
        st.metric("Processing", f"{pred['processing_time_ms']}ms")

# Feature Importance
st.divider()
st.subheader("🔍 Feature Importance")

if api_connected:
    try:
        model_info = requests.get(f"{API_URL}/model/info", timeout=2).json()
        if model_info.get('feature_importance'):
            importance_df = pd.DataFrame(model_info['feature_importance'])
            
            fig = px.bar(
                importance_df,
                x='importance',
                y='feature',
                orientation='h',
                title="Top 10 Most Important Features for Fraud Detection",
                labels={'importance': 'Importance Score', 'feature': 'Feature'},
                color='importance',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
    except:
        st.info("Feature importance not available")

# Simulate real-time monitoring
st.divider()
st.subheader("📈 Real-time Transaction Monitor")

# Generate sample data for demonstration
n_transactions = 100
end_time = datetime.now()
start_time = end_time - timedelta(minutes=30)
timestamps = [start_time + timedelta(seconds=x*18) for x in range(n_transactions)]

# Generate realistic fraud probabilities (mostly low, occasional high)
fraud_probs = np.random.beta(1, 15, n_transactions)  # Mostly low probability
fraud_detected = (fraud_probs > 0.7).astype(int)

monitor_df = pd.DataFrame({
    'timestamp': timestamps,
    'fraud_probability': fraud_probs,
    'fraud_detected': fraud_detected,
    'amount': np.random.exponential(100, n_transactions).round(2)
})

# Create two charts
col1, col2 = st.columns(2)

with col1:
    # Fraud probability over time
    fig = go.Figure()
    
    # Add probability line
    fig.add_trace(go.Scatter(
        x=monitor_df['timestamp'],
        y=monitor_df['fraud_probability'],
        mode='lines',
        name='Fraud Probability',
        line=dict(color='red', width=2)
    ))
    
    # Add fraud detection markers
    fraud_df = monitor_df[monitor_df['fraud_detected'] == 1]
    if not fraud_df.empty:
        fig.add_trace(go.Scatter(
            x=fraud_df['timestamp'],
            y=fraud_df['fraud_probability'],
            mode='markers',
            name='Fraud Detected',
            marker=dict(color='darkred', size=10, symbol='x')
        ))
    
    # Add threshold line
    fig.add_hline(y=0.7, line_dash="dash", line_color="gray", 
                  annotation_text="Alert Threshold")
    
    fig.update_layout(
        title="Fraud Probability Over Time (Live Monitor)",
        xaxis_title="Time",
        yaxis_title="Fraud Probability",
        height=400,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Amount distribution by fraud status
    fig = px.box(
        monitor_df,
        x='fraud_detected',
        y='amount',
        title="Transaction Amount Distribution",
        labels={'fraud_detected': 'Fraud Detected', 'amount': 'Amount ($)'},
        color='fraud_detected',
        color_discrete_map={0: 'green', 1: 'red'}
    )
    fig.update_layout(height=400)
    fig.update_xaxis(ticktext=['Normal', 'Fraud'], tickvals=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

# Summary stats
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Transactions (Demo)", len(monitor_df))
with col2:
    fraud_count = monitor_df['fraud_detected'].sum()
    st.metric("Fraud Detected", fraud_count)
with col3:
    fraud_rate = monitor_df['fraud_detected'].mean()
    st.metric("Fraud Rate", f"{fraud_rate:.1%}")
with col4:
    avg_amount = monitor_df['amount'].mean()
    st.metric("Avg Amount", f"${avg_amount:.2f}")

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 10px;'>
        🛡️ Fraud Detection System | Built with FastAPI, Scikit-learn, and Streamlit<br>
        Monitor transactions in real-time and detect fraudulent patterns
    </div>
    """,
    unsafe_allow_html=True
)

# Auto-refresh
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
