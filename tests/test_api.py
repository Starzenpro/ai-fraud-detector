from fastapi.testclient import TestClient
from app.api.fraud_api import app

ROW = dict(transaction_id="demo", timestamp="2026-01-01T10:00:00", customer_id="c1",
           merchant_id="m1", merchant_category="retail", customer_type="regular",
           amount=50, distance_from_home=15, distance_from_last_transaction=10,
           ratio_to_median_purchase_price=1, repeat_retailer=1, used_chip=1,
           used_pin_number=1, online_order=0)


def test_demo(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"]
        assert client.get("/demo").status_code == 200
        single = client.post("/predict", json=ROW).json()
        assert 0 <= single["fraud_probability"] <= 1
        result = client.post("/predict/batch", json={"transactions": [ROW, ROW]}).json()
        assert result["summary"]["total_transactions"] == 2
        assert result["predictions"][0]["fraud_probability"] == single["fraud_probability"]
        assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
        for field, value in [("amount", -1), ("timestamp", "bad"), ("online_order", 3)]:
            assert client.post("/predict", json={**ROW, field: value}).status_code == 422
