"""Simple front end: shows every function of the quantum part and the ML part.

This is a plain placeholder page. The final, designed front end will replace it.
Run with: streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

from packet_ml import MODEL_FILE, analyze_log, predict_packet, train
from quantum_crypto import decrypt, encrypt

st.set_page_config(page_title="Quantum + AI Network Security")
st.title("Quantum + AI Network Security")
st.caption("Plain demo page. The final front end will be added later.")

if not os.path.exists(MODEL_FILE):  # first run: train the ML model once
    with st.spinner("Training the packet model (first run only)..."):
        train()

tab1, tab2, tab3 = st.tabs(["Encrypt a message", "Check one packet", "Upload a CSV"])

# ---------- Tab 1: quantum encryption ----------
with tab1:
    st.subheader("Quantum one-time pad")
    message = st.text_input("Message", "Meet at the server room at 9")
    use_ibm = st.checkbox("Use a real IBM Quantum computer (needs an IBM account, slow)")

    if st.button("Encrypt"):
        try:
            with st.spinner("Making a quantum key..."):
                cipher_hex, key_hex = encrypt(message, use_ibm=use_ibm)
            st.session_state["cipher"] = cipher_hex  # fill the boxes below
            st.session_state["key"] = key_hex
        except Exception as error:
            st.error(f"Encryption failed: {error}")

    st.write("Decrypt")
    cipher_hex = st.text_input("Encrypted message (hex)", key="cipher")
    key_hex = st.text_input("Key (hex)", key="key")
    if st.button("Decrypt"):
        try:
            st.success(f"Decrypted message: {decrypt(cipher_hex, key_hex)}")
        except Exception as error:  # wrong key, wrong length or not hex
            st.error(f"Could not decrypt: {error}")

# ---------- Tab 2: check one packet ----------
with tab2:
    st.subheader("Is this packet an attack?")
    packet_size = st.number_input("Packet size (bytes)", 0, 65535, 60)
    protocol = st.selectbox("Protocol", ["TCP", "UDP", "ICMP"])
    src_port = st.number_input("Source port", 0, 65535, 50000)
    dst_port = st.number_input("Destination port", 0, 65535, 80)
    packets_per_sec = st.number_input("Packets per second", 0, 100000, 4000)
    duration_ms = st.number_input("Duration (ms)", 0, 100000, 100)
    syn_flag = st.checkbox("SYN flag set", value=True)

    if st.button("Check packet"):
        label = predict_packet(packet_size, protocol, src_port, dst_port,
                               packets_per_sec, duration_ms, int(syn_flag))
        if label == "normal":
            st.success("normal")
        else:
            st.error(f"Attack: {label}")

# ---------- Tab 3: upload a CSV ----------
with tab3:
    st.subheader("Check a whole log file")
    st.write("Columns needed: packet_size, protocol, src_port, dst_port, "
             "packets_per_sec, duration_ms, syn_flag")
    uploaded = st.file_uploader("CSV file", type="csv")
    use_sample = st.checkbox("No file? Use packets.csv from the project")

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif use_sample:
        df = pd.read_csv("packets.csv")

    if df is not None:
        try:
            result = analyze_log(df)
        except ValueError as error:  # missing columns or unknown protocol
            st.error(str(error))
        else:
            attacks = (result["prediction"] != "normal").sum()
            st.write(f"{len(result)} packets, {attacks} flagged as attacks")
            st.write(result["prediction"].value_counts())
            if "label" in result.columns:  # the file has the true answers too
                accuracy = (result["label"] == result["prediction"]).mean()
                st.write(f"Accuracy against the 'label' column: {accuracy:.1%}")
            st.dataframe(result)
            st.download_button("Download results", result.to_csv(index=False),
                               "results.csv", "text/csv")
