import streamlit as st
from backend import Backend, header


@st.cache_resource
def start():
    from app.api.fraud_api import app
    return Backend(app)


header("Transaction risk explorer", "Score a fictional purchase with an 80-tree random forest trained on 6,000 synthetic transactions.")
api = start()
with st.form("transaction"):
    a, b = st.columns(2)
    amount = a.number_input("Amount (USD)", 0., 100000., 1250.)
    distance = b.number_input("Distance from home (km)", 0., 10000., 650.)
    ratio = a.number_input("Purchase / median price", 0., 1000., 5.)
    previous = b.number_input("Distance from last purchase (km)", 0., 10000., 20.)
    online = a.checkbox("Online order", True)
    chip = b.checkbox("Chip used")
    pin = a.checkbox("PIN used")
    repeat = b.checkbox("Repeat retailer")
    st.form_submit_button("Score purchase", type="primary")
row = dict(transaction_id="demo", timestamp="2026-01-01T12:00:00", customer_id="demo",
           merchant_id="sample", merchant_category="retail", customer_type="regular",
           amount=amount, distance_from_home=distance, distance_from_last_transaction=previous,
           ratio_to_median_purchase_price=ratio, repeat_retailer=int(repeat),
           used_chip=int(chip), used_pin_number=int(pin), online_order=int(online))
result = api.request("/predict", row)
a, b, c = st.columns(3)
a.metric("Model score", f"{result['fraud_probability']:.1%}")
b.metric("Risk band", result["risk_level"])
c.metric("Inference", f"{result['processing_time_ms']} ms")
st.caption("This synthetic score is uncalibrated. Do not use it for payment decisions.")
if st.button("Compare with a small local purchase"):
    other = dict(row, transaction_id="local", amount=10, distance_from_home=1,
                 ratio_to_median_purchase_price=1, online_order=0, used_chip=1)
    st.dataframe(api.request("/predict/batch", {"transactions": [row, other]})["predictions"])
with st.expander("Model and features"):
    st.json(api.request("/model/info"))
