# ML part: packet classifier

Author: **Mustafa L. Saiwan**

Labels each network packet as `normal`, `dos`, `port_scan` or `brute_force`.

## Run

```bash
pip install -r requirements-ml.txt
python packet_ml.py
```

`packets.csv` (2,000 packets) is created automatically if it is missing. Training saves `model.pkl` next to `packet_ml.py`; `analyze_log()` and `predict_packet()` train it first if it is missing or older than `packets.csv`.

## What each class looks like in the data

| Class | Count | Fingerprint |
| --- | --- | --- |
| normal | 1,200 | 200-1500 bytes, 1-90 packets/s, common service ports |
| dos | 300 | flood of small packets to a web or DNS port (80, 443, 53), 500-5000 packets/s, lasts 100-5000 ms |
| port_scan | 300 | tiny SYN probes (40-100 bytes) that end within 80 ms, to any port, 20-5000 packets/s |
| brute_force | 200 | repeated logins to FTP, SSH, Telnet or RDP (21, 22, 23, 3389), 60-1000 packets/s, 500-8000 ms |

Attack speeds overlap on purpose. In the first version only `dos` packets ever went above 300 packets/s, so the model learned "fast means dos" and called every fast scan or fast brute force `dos`.

## Results

| Model | Test accuracy (400 unseen packets) |
| --- | --- |
| Decision Tree (max_depth 5) | 98.8% |
| Random Forest (100 trees), used by the app | 99.8% |

The data is synthetic (generated from rules in `make_dataset.py`), so accuracy on real network traffic would likely be lower.

## Use from app.py

```python
from packet_ml import analyze_log, predict_packet, predict_packet_proba

label = predict_packet(120, "TCP", 50000, 80, 4000, 1500, 1)        # "dos"
sure = predict_packet_proba(120, "TCP", 50000, 80, 4000, 1500, 1)  # {"dos": 1.0, ...}
table = analyze_log(dataframe)                                     # adds a "prediction" column
```

`prepare()` accepts protocol names in any case and with spaces. A non-numeric value, an empty cell or an unknown protocol raises `ValueError` naming the CSV line.
