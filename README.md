# Transaction risk explorer

**[Open the live Python app ↗](https://starzenpro-fraud.streamlit.app/)** · [Instant browser version](https://starzenpro.github.io/Starzenpro/#fraud)

Score a fictional purchase with a server-trained random forest and compare two transactions. The [server app](cloud/streamlit_app.py) runs on Streamlit Community Cloud. If it is asleep, select the wake-up option and allow time for startup. Use sample data only. Temporary state can reset.

Explore how a random forest responds to changes in a simulated card purchase. The FastAPI demo trains on 6,000 generated transactions at startup and scores requests in memory.

![Interactive transaction form with the random forest score and risk band](docs/demo.jpg)

## Run locally

Leave `MODEL_PATH` unset to use the seeded synthetic model. Run these commands from the repository root in a Bash terminal with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.api.fraud_api:app --host 127.0.0.1 --port 8000
```

Open the [transaction explorer](http://127.0.0.1:8000/demo). Observe the initial score, then set the amount, distance and purchase ratio to 1 and press **Score transaction**. The score should fall. The remaining card and channel fields stay fixed so you can compare scenarios.

## How it works

[The generator](app/utils/data_generator.py) injects synthetic patterns into 3% of transactions. The [demo model](app/models/demo.py) uses eight numeric features and 80 trees. The API labels scores below 0.5 low, 0.5 to below 0.8 medium, and 0.8 or higher high. These are illustrative thresholds. The score is uncalibrated and unsuitable for real payment decisions.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check the model is loaded |
| `GET /model/info` | Inspect input features and model importances |
| `POST /predict` | Score one transaction |
| `POST /predict/batch` | Score 1–100 transactions and return a summary |

## Verification

Run `python -m pytest -q`. The test checks startup, the page, consistent single and batch predictions, and validation of malformed requests. Use the [interactive API](http://127.0.0.1:8000/docs) to inspect the input schema.

The default demo uses no downloaded model. The optional `MODEL_PATH` adapter is for trusted, compatible joblib artifacts only. Loading untrusted serialized Python objects can execute code. Keep the demo on loopback and use fictional transactions.
