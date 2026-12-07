# Solar Panel Yield Estimator

Programming For AI (BAI-3C) — FAST NUCES Karachi Campus  
Group Members: 25k-0101 Adeel Sabar, 25K-0019 Syed Yahya Raza, 25k-0033 Huzaifa Iftikhar

## Setup & Run

```powershell
pip install -r requirements.txt
python -m pytest -v
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.
