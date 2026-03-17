import requests
import random
import time
from datetime import datetime

# Configuration
API_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("\n🔍 Testing Health Endpoint...")
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health: {data['status']}")
            print(f"   Model loaded: {data['model_loaded']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return False

def test_single_prediction():
    """Test single prediction endpoint"""
    print("\n🔍 Testing Single Prediction...")
    
    # Create test transaction
    transaction = {
        "transaction_id": f"TXN_{int(time.time())}",
        "timestamp": datetime.now().isoformat(),
        "customer_id": f"CUST_{random.randint(1000, 9999)}",
        "merchant_id": f"MERCH_{random.randint(100, 999)}",
        "merchant_category": random.choice(['retail', 'grocery', 'travel']),
        "customer_type": "regular",
        "amount": round(random.uniform(10, 1000), 2),
        "distance_from_home": round(random.uniform(0, 100), 2),
        "distance_from_last_transaction": round(random.uniform(0, 50), 2),
        "ratio_to_median_purchase_price": round(random.uniform(0.5, 2), 2),
        "repeat_retailer": random.choice([0, 1]),
        "used_chip": random.choice([0, 1]),
        "used_pin_number": random.choice([0, 1]),
        "online_order": random.choice([0, 1])
    }
    
    print(f"📤 Transaction: {transaction['transaction_id']}")
    print(f"   Amount: ${transaction['amount']}")
    
    try:
        response = requests.post(f"{API_URL}/predict", json=transaction, timeout=5)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction successful!")
            print(f"   Fraud: {'🚨 YES' if result['is_fraud'] else '✅ NO'}")
            print(f"   Probability: {result['fraud_probability']:.2%}")
            print(f"   Risk Level: {result['risk_level']}")
            print(f"   Processing: {result['processing_time_ms']}ms")
            return result
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_batch_prediction(n=5):
    """Test batch prediction endpoint"""
    print(f"\n🔍 Testing Batch Prediction ({n} transactions)...")
    
    transactions = []
    for i in range(n):
        transactions.append({
            "transaction_id": f"TXN_{int(time.time())}_{i}",
            "timestamp": datetime.now().isoformat(),
            "customer_id": f"CUST_{random.randint(1000, 9999)}",
            "merchant_id": f"MERCH_{random.randint(100, 999)}",
            "merchant_category": random.choice(['retail', 'grocery', 'travel']),
            "customer_type": "regular",
            "amount": round(random.uniform(10, 1000), 2),
            "distance_from_home": round(random.uniform(0, 100), 2),
            "distance_from_last_transaction": round(random.uniform(0, 50), 2),
            "ratio_to_median_purchase_price": round(random.uniform(0.5, 2), 2),
            "repeat_retailer": random.choice([0, 1]),
            "used_chip": random.choice([0, 1]),
            "used_pin_number": random.choice([0, 1]),
            "online_order": random.choice([0, 1])
        })
    
    try:
        response = requests.post(f"{API_URL}/predict/batch", json={"transactions": transactions}, timeout=10)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Batch prediction successful!")
            print(f"📊 Summary:")
            print(f"   Total: {result['summary']['total_transactions']}")
            print(f"   Fraud detected: {result['summary']['fraud_detected']}")
            print(f"   Fraud rate: {result['summary']['fraud_rate']:.2%}")
            print(f"   Processing time: {result['summary']['batch_processing_time_ms']}ms")
            return result
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_model_info():
    """Test model info endpoint"""
    print("\n🔍 Getting Model Info...")
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=2)
        if response.status_code == 200:
            info = response.json()
            print(f"✅ Model info retrieved")
            print(f"   Model type: {info.get('model_type')}")
            print(f"   Features: {info.get('n_features')}")
            if info.get('feature_importance'):
                print(f"\n🔥 Top 5 Features:")
                for i, feat in enumerate(info['feature_importance'][:5], 1):
                    print(f"   {i}. {feat['feature']}: {feat['importance']:.4f}")
        else:
            print(f"❌ Failed to get model info")
    except Exception as e:
        print(f"❌ Error: {e}")

def run_stress_test(n=10):
    """Run a simple stress test"""
    print(f"\n🔧 Running Stress Test ({n} requests)...")
    success = 0
    times = []
    
    for i in range(n):
        start = time.time()
        transaction = {
            "transaction_id": f"STRESS_{i}",
            "timestamp": datetime.now().isoformat(),
            "customer_id": "CUST_STRESS",
            "merchant_id": "MERCH_STRESS",
            "merchant_category": "retail",
            "customer_type": "regular",
            "amount": 100.00,
            "distance_from_home": 10.0,
            "distance_from_last_transaction": 5.0,
            "ratio_to_median_purchase_price": 1.0,
            "repeat_retailer": 1,
            "used_chip": 1,
            "used_pin_number": 1,
            "online_order": 0
        }
        
        try:
            response = requests.post(f"{API_URL}/predict", json=transaction, timeout=2)
            if response.status_code == 200:
                success += 1
                times.append((time.time() - start) * 1000)
            print(f"   Request {i+1}/{n}: {'✅' if response.status_code==200 else '❌'}")
        except:
            print(f"   Request {i+1}/{n}: ❌")
    
    if times:
        print(f"\n📊 Stress Test Results:")
        print(f"   Success rate: {success/n:.1%}")
        print(f"   Avg response time: {sum(times)/len(times):.2f}ms")
        print(f"   Min response time: {min(times):.2f}ms")
        print(f"   Max response time: {max(times):.2f}ms")

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 FRAUD DETECTION SYSTEM TEST SUITE")
    print("=" * 60)
    
    # Test health
    if not test_health():
        print("\n❌ API not available. Make sure the backend is running:")
        print("   uvicorn app.api.fraud_api:app --reload --host 0.0.0.0 --port 8000")
        exit(1)
    
    # Test single prediction
    test_single_prediction()
    
    # Test batch prediction
    test_batch_prediction(3)
    
    # Get model info
    test_model_info()
    
    # Run stress test
    run_stress_test(5)
    
    print("\n" + "=" * 60)
    print("✅ TESTING COMPLETE")
    print("=" * 60)
