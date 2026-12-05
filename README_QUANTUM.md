# Quantum part: quantum key + one-time pad

Encrypts a message with a key made by qubits, and decrypts it again.

## Run

```bash
pip install -r requirements-quantum.txt
python quantum_crypto.py
```

This prints the circuit, checks that about 50% of the key bits are 1, and encrypts and decrypts a test message (the Week 1 gate: decrypt works).

## How it works

1. **Circuit:** 8 qubits, a Hadamard gate on each, then measure. Each qubit is 50% 0 and 50% 1, so one run (shot) gives 8 random bits = 1 random byte.
2. **Key:** run the circuit once for every byte of the message (`shots = message length`).
3. **Encrypt:** message byte XOR key byte. **Decrypt:** cipher byte XOR the same key byte.

This is a one-time pad: the key is as long as the message and must be used only once. If someone gets the key, they can read the message, so in the demo the key is shown on screen only to prove decryption works.

## Use from app.py

```python
from quantum_crypto import encrypt, decrypt

cipher_hex, key_hex = encrypt("Meet at 9")   # both are hex text, easy to show
message = decrypt(cipher_hex, key_hex)       # "Meet at 9"
```

Non-English text works too, because the XOR is done on the UTF-8 bytes.

## Simulator vs. real quantum computer

By default the circuit runs on Qiskit's `StatevectorSampler` on the laptop. The simulator picks results with a normal (pseudo-random) number generator, so say so in the presentation: **true** quantum randomness needs real hardware.

To run on IBM Quantum (free account, may wait in a queue):

```bash
pip install qiskit-ibm-runtime
```

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="YOUR_API_KEY", channel="ibm_quantum_platform")  # once

cipher_hex, key_hex = encrypt("Meet at 9", use_ibm=True)
```

Never put the API key in the code you upload to GitHub.
