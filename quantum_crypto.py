"""Quantum part: make a random key with qubits and use it as a one-time pad.

How it works
  1. 8 qubits start at 0. A Hadamard gate puts each one in a 50/50 superposition.
  2. Measuring the 8 qubits gives 8 random bits = 1 random byte (0-255).
     One "shot" of the circuit = one byte, so we run as many shots as we need bytes.
  3. Encrypt: message byte XOR key byte. Decrypt: cipher byte XOR the same key byte.
     XOR twice with the same key gives back the original (that is the one-time pad).

Runs on the Qiskit simulator on the laptop (default) or on a real IBM Quantum computer.
"""
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

N_QUBITS = 8  # 8 qubits -> 8 bits -> 1 byte per shot


def make_circuit():
    """8 qubits, a Hadamard gate on each, then measure them all."""
    circuit = QuantumCircuit(N_QUBITS)
    circuit.h(range(N_QUBITS))  # every qubit becomes 50% 0, 50% 1
    circuit.measure_all()       # results go into a register called "meas"
    return circuit


def generate_key(n_bytes, use_ibm=False):
    """Function 1: return n_bytes random bytes made by the quantum circuit."""
    if n_bytes <= 0:
        return b""
    circuit = make_circuit()
    if use_ibm:
        bitstrings = _run_on_ibm(circuit, n_bytes)
    else:
        job = StatevectorSampler().run([circuit], shots=n_bytes)
        bitstrings = job.result()[0].data.meas.get_bitstrings()
    # each bitstring looks like "10110010"; base 2 turns it into one number 0-255
    return bytes(int(bits, 2) for bits in bitstrings)


def encrypt(message, use_ibm=False):
    """Function 2: returns (cipher_hex, key_hex). Keep the key secret; use it once."""
    data = message.encode("utf-8")                    # text -> bytes (Arabic works too)
    key = generate_key(len(data), use_ibm)            # one key byte for every message byte
    cipher = bytes(d ^ k for d, k in zip(data, key))  # ^ is XOR
    return cipher.hex(), key.hex()                    # hex = printable text for the app


def decrypt(cipher_hex, key_hex):
    """Function 3: XOR the cipher with the same key to get the message back."""
    cipher, key = bytes.fromhex(cipher_hex), bytes.fromhex(key_hex)
    if len(key) != len(cipher):
        raise ValueError("The key must be exactly as long as the encrypted message")
    data = bytes(c ^ k for c, k in zip(cipher, key))
    return data.decode("utf-8")


def _run_on_ibm(circuit, shots):
    """Same circuit on real IBM Quantum hardware (true quantum randomness).

    Needs: pip install qiskit-ibm-runtime, and your IBM Quantum API key saved once with
    QiskitRuntimeService.save_account(...). A real run can wait in a queue for minutes.
    """
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    backend = QiskitRuntimeService().least_busy(operational=True, simulator=False)
    job = SamplerV2(mode=backend).run([transpile(circuit, backend)], shots=shots)
    return job.result()[0].data.meas.get_bitstrings()


if __name__ == "__main__":  # runs only with: python quantum_crypto.py
    import sys
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252, which
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # cannot print the circuit
    print("The circuit (H = Hadamard gate, then measure):")
    print(make_circuit().draw())

    key = generate_key(1000)
    ones = sum(bin(b).count("1") for b in key) / (len(key) * 8)
    print(f"\n1,000 key bytes: {ones:.1%} of the bits are 1 (should be close to 50%)")

    message = "Meet at the server room at 9"
    cipher_hex, key_hex = encrypt(message)
    print("\nMessage:  ", message)
    print("Key:      ", key_hex)
    print("Encrypted:", cipher_hex)
    result = decrypt(cipher_hex, key_hex)
    print("Decrypted:", result)
    assert result == message, "Round trip failed"

    wrong_key = generate_key(len(message.encode("utf-8")))
    garbage = bytes(c ^ k for c, k in zip(bytes.fromhex(cipher_hex), wrong_key))
    print("Wrong key gives:", garbage.decode("utf-8", errors="replace"))

    arabic = "مرحبا"  # non-English text works too, because we XOR the UTF-8 bytes
    assert decrypt(*encrypt(arabic)) == arabic
    print("\nRound trip works: decrypt(encrypt(message)) == message")
