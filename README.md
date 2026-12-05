# QLOG-Network

Quantum + AI network security, a university project in three Python files:

| File | Job |
| --- | --- |
| `quantum_crypto.py` | Quantum random key (8 qubits + Hadamard) and one-time pad encrypt / decrypt. See [README_QUANTUM.md](README_QUANTUM.md) |
| `packet_ml.py` | Classifies packets as normal, dos, port_scan or brute_force. See [README_ML.md](README_ML.md) |
| `app.py` | Web page that shows both parts (plain version; the final front end comes later) |

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run trains the packet model and saves `model.pkl`. The page has three tabs:

1. **Encrypt a message:** make a quantum key, encrypt, then decrypt with the key.
2. **Check one packet:** enter packet values, get normal (green) or the attack type (red).
3. **Upload a CSV:** check a whole log file, or tick the box to use `packets.csv`.

Step-by-step guide with screenshots: [docs/QLOG_How_To_Use.pdf](docs/QLOG_How_To_Use.pdf)
