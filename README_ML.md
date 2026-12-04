# ML part: packet classifier

Author: **Mustafa L. Saiwan**

Labels each network packet as `normal`, `dos`, `port_scan` or `brute_force`.

## Run

```bash
pip install -r requirements-ml.txt
python packet_ml.py
```

`packets.csv` (2,000 packets) is created automatically if it is missing. Training saves `model.pkl`.

## Results

| Model | Test accuracy (400 unseen packets) |
| --- | --- |
| Decision Tree (max_depth 5) | 98.0% |
| Random Forest (100 trees), used by the app | 99.5% |

The data is synthetic (generated from rules in `make_dataset.py`), so accuracy on real network traffic would likely be lower.

## Use from app.py

```python
from packet_ml import predict_packet, analyze_log

label = predict_packet(60, "TCP", 50000, 80, 4000, 100, 1)  # "dos"
table = analyze_log(dataframe)                              # adds a "prediction" column
```

Run `python packet_ml.py` once first so that `model.pkl` exists.
