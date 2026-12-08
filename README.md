# QLOG-Network

Quantum + AI network security, a university project in three Python files:

| File | Job |
| --- | --- |
| `quantum_crypto.py` | Quantum random key (8 qubits + Hadamard) and one-time pad encrypt / decrypt. See [README_QUANTUM.md](README_QUANTUM.md) |
| `packet_ml.py` | Classifies packets as normal, dos, port_scan or brute_force. See [README_ML.md](README_ML.md) |
| `app.py` | QLOG Network Lab, the Streamlit front end for both parts (dark theme in `.streamlit/config.toml`) |

## Run

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows you can also run `.\run.bat` (or double-click it). Use `python -m streamlit` rather than plain `streamlit`: the plain command is often not on PATH on Windows and fails with "'streamlit' is not recognized".

Open http://localhost:8501. The first run trains the packet model and saves `model.pkl`; it is retrained automatically whenever `packets.csv` is newer. The app has three tabs:

1. **MESSAGE LAB:** press **Use demo message** (or type one), **Encrypt**, then **Decrypt**. The three stages show the original message, the ciphertext with its one-time key, and the recovered message. The expander under them lists the measured qubit bits behind each key byte.
2. **PACKET CHECK:** load a preset, one per class (**Web request**, **Traffic burst**, **Port scan**, **Brute force**), or enter your own values, and press **Check packet**. The result panel shows the exact class `predict_packet()` returned (CLEAR for normal, FLAGGED in amber for an attack) and the model's confidence for each class.
3. **CSV CAPTURE:** upload a CSV or pick **Synthetic sample** (`packets.csv`). You get Total / Normal / Flagged counts, a chart of predictions by class, a filterable table and a CSV download. A time-range filter appears when the file has a `timestamp` (or `time`, `datetime`, `date`, `ts`) column.

The app only encrypts messages and analyzes packets offline. It does not enforce firewall rules, monitor live traffic or read OS telemetry.

Step-by-step guide with screenshots: [docs/QLOG_How_To_Use.pdf](docs/QLOG_How_To_Use.pdf) (shows the earlier plain layout and the first model's numbers).

Simple 4-page explanation of the project in Arabic, with screenshots and likely committee questions: [docs/QLOG_Project_Guide_AR.pdf](docs/QLOG_Project_Guide_AR.pdf).
