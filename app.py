"""QLOG Network Lab: Streamlit front end for the quantum and ML parts.

Tabs: MESSAGE LAB (quantum one-time pad), PACKET CHECK (one packet),
CSV CAPTURE (a whole log file). The backend lives in quantum_crypto.py and
packet_ml.py; this file only calls their public functions.

Run with: streamlit run app.py
"""
import html
import io
from datetime import timedelta
import os

import altair as alt
import pandas as pd
import streamlit as st

# ---------- Backend (each part may be missing on a machine) ----------
try:
    from quantum_crypto import decrypt, encrypt
    import qiskit
    CRYPTO_ERROR = None
except Exception as error:  # usually: qiskit is not installed
    CRYPTO_ERROR = f"{type(error).__name__}: {error}"

try:
    from packet_ml import (FEATURES, MODEL_FILE, PROTOCOLS, analyze_log, load_model,
                           predict_packet, predict_packet_proba)
    from make_dataset import DATASET_FILE, make_dataset
    ML_ERROR = None
except Exception as error:  # usually: scikit-learn or pandas is missing
    ML_ERROR = f"{type(error).__name__}: {error}"

NAVY, PANEL, LINE = "#0B1220", "#131E30", "#263752"
CYAN, VIOLET, AMBER = "#50D5F2", "#A78BFA", "#FFB65C"
TEXT, MUTED = "#E8EEF8", "#A9B7CC"

DEMO_MESSAGE = "Hello, QLOG!"
TIME_COLUMNS = ("timestamp", "time", "datetime", "date", "ts")
PRESETS = {  # one per class; the trained model gives each its own label (checked in testing)
    "Web request": dict(pk_size=900, pk_proto="TCP", pk_src=50000, pk_dst=443,
                        pk_pps=30, pk_dur=1200, pk_syn=False),
    "Traffic burst": dict(pk_size=120, pk_proto="TCP", pk_src=50000, pk_dst=80,
                          pk_pps=4000, pk_dur=1500, pk_syn=True),
    "Port scan": dict(pk_size=60, pk_proto="TCP", pk_src=50000, pk_dst=3306,
                      pk_pps=300, pk_dur=5, pk_syn=True),
    "Brute force": dict(pk_size=200, pk_proto="TCP", pk_src=50000, pk_dst=22,
                        pk_pps=120, pk_dur=2500, pk_syn=True),
}
CLASS_NOTES = {"normal": "ordinary traffic", "dos": "flood of packets to one service",
               "port_scan": "tiny probes that end at once", "brute_force": "repeated logins"}
CLASSIFIER_NAMES = {"RandomForestClassifier": "Random Forest",
                    "DecisionTreeClassifier": "Decision Tree"}


# ---------- Page setup ----------
def setup_page():
    st.set_page_config(page_title="QLOG Network Lab", layout="wide")
    st.html(f"""<style>
    .stApp {{ background: radial-gradient(1100px 420px at 50% -8%, rgba(80,213,242,.07), transparent 65%), {NAVY}; }}
    .block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1600px; }}
    h1, h2, h3 {{ letter-spacing: 0; }}
    /* bordered panels with small corner ticks, as on a console */
    div[class*="st-key-panel_"], div[class*="st-key-cipher_"] {{
        background: {PANEL}; border-radius: 8px; position: relative; }}
    div[class*="st-key-panel_"]::before, div[class*="st-key-cipher_"]::before,
    div[class*="st-key-panel_"]::after, div[class*="st-key-cipher_"]::after {{
        content: ""; position: absolute; width: 12px; height: 12px; pointer-events: none; opacity: .75; }}
    div[class*="st-key-panel_"]::before, div[class*="st-key-cipher_"]::before {{
        top: -1px; left: -1px; border-top: 2px solid {CYAN}; border-left: 2px solid {CYAN}; border-top-left-radius: 8px; }}
    div[class*="st-key-panel_"]::after, div[class*="st-key-cipher_"]::after {{
        bottom: -1px; right: -1px; border-bottom: 2px solid {CYAN}; border-right: 2px solid {CYAN}; border-bottom-right-radius: 8px; }}
    div[class*="st-key-cipher_"]::before, div[class*="st-key-cipher_"]::after {{ border-color: {VIOLET}; }}
    /* panel title strip: spans the panel's full width, like a console header */
    .qlog-title {{ display: flex; justify-content: space-between; align-items: center; gap: 12px;
        margin: -17px -17px 4px; padding: 10px 17px; background: #0F1828;
        border-bottom: 1px solid {LINE}; border-radius: 8px 8px 0 0;
        font-size: .82rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: {TEXT}; }}
    .qlog-title b {{ color: {CYAN}; margin-right: 8px; }}
    .qlog-title .meta {{ color: {MUTED}; font-weight: 600; letter-spacing: .04em; text-transform: none; }}
    .qlog-title.violet, .qlog-title.violet b {{ color: {VIOLET}; }}
    .qlog-title.violet {{ background: rgba(167,139,250,.08); border-bottom-color: rgba(167,139,250,.35); }}
    div[class*="st-key-cipher_"] {{
        border: 1px solid rgba(167,139,250,.6) !important;
        box-shadow: 0 0 0 1px rgba(167,139,250,.18), 0 0 26px rgba(167,139,250,.20); }}
    /* tabs */
    button[data-baseweb="tab"] p {{ font-size: 1.05rem; font-weight: 600; letter-spacing: .08em; }}
    /* cyan primary buttons need dark text to stay readable */
    button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primary"] * ,
    button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primaryFormSubmit"] * {{
        color: {NAVY} !important; font-weight: 700; }}
    .qlog-head {{ display: flex; justify-content: space-between; align-items: center;
        gap: 24px; flex-wrap: wrap; background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px;
        padding: 14px 20px; margin-bottom: 4px; }}
    .qlog-brand {{ font-size: 1.55rem; font-weight: 800; color: {TEXT}; line-height: 1.1;
        letter-spacing: .06em; text-transform: uppercase; }}
    .qlog-brand span {{ color: {CYAN}; }}
    .qlog-brand em {{ font-style: normal; color: {LINE}; margin: 0 12px; font-weight: 400; }}
    .qlog-brand small {{ font-size: 1rem; color: {CYAN}; font-weight: 600; letter-spacing: .1em; opacity: .85; }}
    .qlog-sub {{ color: {MUTED}; font-size: .95rem; margin-top: 4px; }}
    .qlog-chips {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .qlog-chip {{ border: 1px solid {LINE}; background: {PANEL}; border-radius: 999px;
        padding: 6px 14px; font-size: .85rem; color: {TEXT}; white-space: nowrap; }}
    .qlog-chip i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        margin-right: 8px; vertical-align: middle; font-style: normal; }}
    .qlog-label {{ font-size: .82rem; font-weight: 700; letter-spacing: .1em;
        text-transform: uppercase; color: {MUTED}; margin-bottom: 8px; }}
    .qlog-label b {{ color: {CYAN}; margin-right: 6px; }}
    .qlog-label.violet, .qlog-label.violet b {{ color: {VIOLET}; }}
    .qlog-mono {{ font-family: ui-monospace, "JetBrains Mono", Consolas, monospace; }}
    .qlog-box {{ font-family: ui-monospace, "JetBrains Mono", Consolas, monospace; font-size: 1.05rem;
        background: {NAVY}; border: 1px solid {LINE}; border-radius: 8px; padding: 12px 14px;
        word-break: break-all; color: {TEXT}; min-height: 3.2rem; }}
    .qlog-box.violet {{ border-color: rgba(167,139,250,.55); color: #D9CCFF; }}
    .qlog-empty {{ color: {MUTED}; font-size: 1rem; padding: 18px 4px; }}
    .qlog-arrow {{ color: {MUTED}; font-size: 2rem; text-align: center; padding-top: 5.5rem; }}
    .qlog-reveal {{ animation: qlogReveal .35s ease-out both; }}
    @keyframes qlogReveal {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
    @media (prefers-reduced-motion: reduce) {{ .qlog-reveal {{ animation: none; }} }}
    .qlog-verdict {{ border-radius: 10px; padding: 22px 24px; border: 1px solid {LINE}; background: {NAVY}; }}
    .qlog-verdict .tag {{ font-size: .9rem; font-weight: 700; letter-spacing: .12em; }}
    .qlog-verdict .big {{ font-size: 3rem; font-weight: 700; line-height: 1.1; margin: 6px 0 4px; }}
    .qlog-verdict.ok {{ border-color: rgba(80,213,242,.55); }}
    .qlog-verdict.ok .tag, .qlog-verdict.ok .big {{ color: {CYAN}; }}
    .qlog-verdict.flag {{ border-color: rgba(255,182,92,.7); background: rgba(255,182,92,.07); }}
    .qlog-verdict.flag .tag, .qlog-verdict.flag .big {{ color: {AMBER}; }}
    .qlog-kv {{ margin: 0; padding: 0; display: grid; grid-template-columns: max-content 1fr; gap: 6px 22px; font-size: 1rem; }}
    .qlog-kv dt {{ color: {MUTED}; }}
    .qlog-kv dd {{ margin: 0; font-family: ui-monospace, "JetBrains Mono", Consolas, monospace; color: {TEXT}; }}
    .qlog-metric {{ background: {PANEL}; border: 1px solid {LINE}; border-top: 3px solid var(--accent);
        border-radius: 8px; padding: 14px 20px 16px; }}
    .qlog-metric .share {{ margin-top: 10px; height: 6px; background: {NAVY}; border-radius: 3px; overflow: hidden; }}
    .qlog-metric .share div {{ height: 100%; background: var(--accent); border-radius: 3px; }}
    .qlog-metric .name {{ color: {MUTED}; font-size: .85rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }}
    .qlog-metric .value {{ font-size: 3rem; font-weight: 700; line-height: 1.15;
        font-variant-numeric: tabular-nums; }}
    .qlog-metric .note {{ color: {MUTED}; font-size: .9rem; }}
    .qlog-note {{ color: {MUTED}; font-size: .9rem; }}
    .qlog-sample {{ display: inline-block; border: 1px solid rgba(167,139,250,.55); color: #D9CCFF;
        border-radius: 6px; padding: 3px 10px; font-size: .85rem; font-weight: 600; letter-spacing: .06em; }}
    </style>""")


def label(text, step=None, violet=False, meta=None):
    """Title strip at the top of a panel (call it first inside the panel)."""
    number = f"<b>{step}</b>" if step else ""
    right = f'<span class="meta">{html.escape(meta)}</span>' if meta else ""
    st.html(f'<div class="qlog-title{" violet" if violet else ""}"><span>{number}{html.escape(text)}</span>{right}</div>')


def panel(key):
    return st.container(border=True, key=f"panel_{key}")


def model_version():
    """Changes whenever model.pkl is rewritten, so cached results are not reused."""
    return os.path.getmtime(MODEL_FILE) if os.path.exists(MODEL_FILE) else 0.0


@st.cache_resource(show_spinner="Training the packet model (first run only)...")
def classifier_name(version=None):
    """Load the saved model (training it if missing or stale) and name its real type."""
    kind = type(load_model()).__name__
    return CLASSIFIER_NAMES.get(kind, kind)


def header():
    if CRYPTO_ERROR:
        crypto = f'<i style="background:{AMBER}"></i>Crypto backend unavailable'
    else:
        crypto = f'<i style="background:{VIOLET}"></i>Qiskit {qiskit.__version__} · local simulator'
    if ML_ERROR:
        ml = f'<i style="background:{AMBER}"></i>Classifier unavailable'
    else:
        ml = f'<i style="background:{CYAN}"></i>{classifier_name(model_version())} classifier · model.pkl'
    st.html(f"""<div class="qlog-head">
      <div><div class="qlog-brand">QLOG <span>Network Lab</span><em>|</em><small>Security demo</small></div>
      <div class="qlog-sub">Quantum one-time pad encryption and ML packet analysis</div></div>
      <div class="qlog-chips"><div class="qlog-chip">{crypto}</div><div class="qlog-chip">{ml}</div></div>
    </div>""")


# ---------- Tab 1: MESSAGE LAB ----------
def worked_example():
    """Fixed values, shown only when the Qiskit backend cannot run."""
    key = bytes.fromhex("3a9f0c51e2774bd8196a05c3")
    data = DEMO_MESSAGE.encode("utf-8")
    cipher = bytes(d ^ k for d, k in zip(data, key))
    return {"message": DEMO_MESSAGE, "cipher": cipher.hex(), "key": key.hex(), "example": True}


def use_demo_message():
    st.session_state.msg_input = DEMO_MESSAGE


def run_encrypt():
    message = st.session_state.get("msg_input", "")
    st.session_state.pop("recovered", None)
    st.session_state.pop("crypto_error", None)
    if not message.strip():
        st.session_state.crypto_error = "Type a message first, or press Use demo message."
        st.session_state.pop("crypto", None)
        return
    try:
        cipher_hex, key_hex = encrypt(message)
        st.session_state.crypto = {"message": message, "cipher": cipher_hex,
                                   "key": key_hex, "example": False}
    except Exception as error:
        st.session_state.crypto_error = f"Encryption failed: {error}"
        st.session_state.pop("crypto", None)


def run_decrypt():
    crypto = st.session_state.get("crypto")
    if not crypto:
        return
    try:
        st.session_state.recovered = decrypt(crypto["cipher"], crypto["key"])
    except Exception as error:
        st.session_state.recovered = None
        st.session_state.crypto_error = f"Decryption failed: {error}"


def qubit_table(key_hex, limit=12):
    """Each key byte is one shot of the 8-qubit circuit: show its bits."""
    key = bytes.fromhex(key_hex)
    rows = "".join(
        f"<tr><td>{i + 1}</td><td class='qlog-mono'>{format(b, '08b')}</td>"
        f"<td class='qlog-mono'>{b:02x}</td></tr>" for i, b in enumerate(key[:limit]))
    more = f"<div class='qlog-note'>First {limit} of {len(key)} shots.</div>" if len(key) > limit else ""
    ones = sum(bin(b).count("1") for b in key) / (len(key) * 8)
    return f"""<table style="width:100%;border-collapse:collapse;font-size:.95rem">
      <tr style="color:{MUTED};text-align:left"><th>Shot</th><th>Measured bits (q7 → q0)</th><th>Key byte</th></tr>
      {rows}</table>{more}
      <div class='qlog-note'>{ones:.0%} of all measured bits are 1 (an even coin gives about 50%).</div>"""


def tab_message_lab():
    left, right = st.columns([1, 2.7], gap="large")
    with left:
        with panel("msg_input"):
            label("Message", meta="UTF-8 text")
            st.text_area("Message", key="msg_input", height=110, label_visibility="collapsed",
                         placeholder="Type a message to encrypt")
            st.button("Use demo message", on_click=use_demo_message, width="stretch")
            st.button("Encrypt", type="primary", on_click=run_encrypt, width="stretch",
                      disabled=bool(CRYPTO_ERROR))
            if CRYPTO_ERROR:
                st.html(f"<div class='qlog-note' style='color:{AMBER}'>The quantum backend could not "
                        f"load ({html.escape(CRYPTO_ERROR)}). Install the requirements to encrypt live. "
                        f"A worked example is shown instead.</div>")
            else:
                st.html("<div class='qlog-note'>8 qubits, a Hadamard gate on each, measured once per "
                        "byte. The key is XORed with the message: a one-time pad.</div>")

    crypto = worked_example() if CRYPTO_ERROR else st.session_state.get("crypto")
    error = st.session_state.get("crypto_error")
    with right:
        if error:
            st.error(error)
        if crypto and crypto.get("example"):
            st.warning("WORKED EXAMPLE: fixed values, not generated by the quantum backend.")
        if crypto and not crypto.get("example") and crypto["message"] != st.session_state.get("msg_input"):
            st.info("The message changed. Press Encrypt to make a new key and ciphertext.")
        s1, ar1, s2, ar2, s3 = st.columns([1, .12, 1.25, .12, 1])
        with s1, panel("stage_original"):
            label("Original message", step="1")
            if crypto:
                st.html(f"<div class='qlog-box qlog-reveal'>{html.escape(crypto['message'])}</div>")
            else:
                st.html("<div class='qlog-empty'>Waiting for a message.</div>")
        ar1.html("<div class='qlog-arrow'>→</div>")
        with s2, st.container(border=True, key="cipher_stage"):
            label("Ciphertext", step="2", violet=True)
            if crypto:
                st.html(f"<div class='qlog-box violet qlog-reveal'>{crypto['cipher']}</div>")
                st.html(f"<div class='qlog-label' style='margin-top:12px'>One-time key (secret)</div>"
                        f"<div class='qlog-box qlog-reveal' style='font-size:.95rem'>{crypto['key']}</div>")
            else:
                st.html("<div class='qlog-empty'>Press Encrypt to make a quantum key.</div>")
        ar2.html("<div class='qlog-arrow'>→</div>")
        with s3, panel("stage_recovered"):
            label("Recovered message", step="3")
            recovered = st.session_state.get("recovered")
            if crypto and crypto.get("example"):
                plain = bytes(c ^ k for c, k in zip(bytes.fromhex(crypto["cipher"]),
                                                    bytes.fromhex(crypto["key"]))).decode()
                st.html(f"<div class='qlog-box'>{html.escape(plain)}</div>")
            elif recovered is not None:
                match = recovered == crypto["message"]
                st.html(f"<div class='qlog-box qlog-reveal'>{html.escape(recovered)}</div>"
                        f"<div class='qlog-note qlog-reveal' style='margin-top:10px;color:{CYAN if match else AMBER}'>"
                        f"{'Match: identical to the original.' if match else 'Mismatch with the original.'}</div>")
            else:
                st.html("<div class='qlog-empty'>Decrypt with the same key to get the text back.</div>")
            st.button("Decrypt", on_click=run_decrypt, width="stretch",
                      disabled=not crypto or bool(crypto.get("example")))

    if crypto and not crypto.get("example"):
        with st.expander("Qubit measurements behind this key"):
            st.html(qubit_table(crypto["key"]))


# ---------- Tab 2: PACKET CHECK ----------
def apply_preset(name):
    st.session_state.update(PRESETS[name])


def matching_preset():
    """The preset whose values are all still in the form, or None once any value is edited."""
    for name, preset in PRESETS.items():
        if all(st.session_state.get(key) == value for key, value in preset.items()):
            return name
    return None


def confidence_rows(proba, chosen):
    """One bar per class, largest first: how many of the trees voted for it."""
    rows = []
    for name, share in sorted(proba.items(), key=lambda item: -item[1]):
        color = (CYAN if name == "normal" else AMBER) if name == chosen else MUTED
        rows.append(f"""<div style="display:grid;grid-template-columns:9.5rem 1fr 3.4rem;gap:10px;
            align-items:center;margin:4px 0"><span class="qlog-mono" style="color:{color}">{html.escape(name)}</span>
            <div style="background:{NAVY};border:1px solid {LINE};border-radius:4px;height:12px">
            <div style="width:{share:.0%};height:100%;background:{color};border-radius:3px"></div></div>
            <span class="qlog-mono" style="text-align:right;color:{color}">{share:.0%}</span></div>""")
    return "".join(rows)


def ensure_packet_defaults():
    for key, value in PRESETS["Web request"].items():
        st.session_state.setdefault(key, value)


def describe(values):
    syn = "SYN set" if values["syn_flag"] else "no SYN"
    return (f"{values['packet_size']:,}-byte {values['protocol']} packets at "
            f"{values['packets_per_sec']:,}/s from port {values['src_port']} to port "
            f"{values['dst_port']}, {values['duration_ms']:,} ms, {syn}.")


def tab_packet_check():
    if ML_ERROR:
        st.error(f"The packet classifier could not load: {ML_ERROR}")
        return
    ensure_packet_defaults()
    left, right = st.columns([1, 1.25], gap="large")
    with left, panel("packet_form"):
        label("Packet values", meta="predict_packet() inputs")
        st.html("<div class='qlog-note' style='margin-bottom:4px'>Start from a preset, one for each "
                "class, or type your own values.</div>")
        buttons = st.columns(2) + st.columns(2)
        for column, name in zip(buttons, PRESETS):
            column.button(name, on_click=apply_preset, args=(name,), width="stretch")
        with st.form("packet"):
            c1, c2 = st.columns(2)
            c1.number_input("Packet size (bytes)", 0, 65535, key="pk_size")
            c2.selectbox("Protocol", list(PROTOCOLS), key="pk_proto")
            c1.number_input("Source port", 0, 65535, key="pk_src")
            c2.number_input("Destination port", 0, 65535, key="pk_dst")
            c1.number_input("Packets per second", 0, 1_000_000, key="pk_pps")
            c2.number_input("Duration (ms)", 0, 10_000_000, key="pk_dur")
            st.toggle("SYN flag set", key="pk_syn")
            submitted = st.form_submit_button("Check packet", type="primary", width="stretch")
    if submitted:
        values = dict(packet_size=st.session_state.pk_size, protocol=st.session_state.pk_proto,
                      src_port=st.session_state.pk_src, dst_port=st.session_state.pk_dst,
                      packets_per_sec=st.session_state.pk_pps, duration_ms=st.session_state.pk_dur,
                      syn_flag=int(st.session_state.pk_syn))
        try:
            st.session_state.packet_result = {"label": str(predict_packet(**values)), "values": values,
                                              "proba": predict_packet_proba(**values),
                                              "preset": matching_preset()}
            st.session_state.pop("packet_error", None)
        except Exception as error:
            st.session_state.packet_error = f"The classifier could not check this packet: {error}"

    with right, panel("packet_result"):
        label("Result", meta=f"{classifier_name(model_version())} classifier")
        result = st.session_state.get("packet_result")
        if st.session_state.get("packet_error"):
            st.error(st.session_state.packet_error)
        elif not result:
            st.html("<div class='qlog-empty'>No packet checked yet. Pick a preset or enter values, "
                    "then press Check packet.</div>")
        else:
            flagged = result["label"] != "normal"
            kind = "flag" if flagged else "ok"
            tag = "FLAGGED · possible attack" if flagged else "CLEAR · normal traffic"
            v = result["values"]
            rows = "".join(f"<dt>{name}</dt><dd>{html.escape(str(v[key]))}</dd>" for name, key in [
                ("Packet size", "packet_size"), ("Protocol", "protocol"), ("Source port", "src_port"),
                ("Destination port", "dst_port"), ("Packets per second", "packets_per_sec"),
                ("Duration (ms)", "duration_ms"), ("SYN flag", "syn_flag")])
            rows = rows.replace("<dt>SYN flag</dt><dd>1</dd>", "<dt>SYN flag</dt><dd>1 (set)</dd>")
            rows = rows.replace("<dt>SYN flag</dt><dd>0</dd>", "<dt>SYN flag</dt><dd>0 (not set)</dd>")
            source = f" · preset: {result['preset']}" if result["preset"] else " · your own values"
            note = CLASS_NOTES.get(result["label"], "")
            st.html(f"""<div class="qlog-verdict {kind} qlog-reveal">
                <div class="tag">{tag}</div>
                <div class="big qlog-mono">{html.escape(result['label'])}</div>
                <div class="qlog-note">{html.escape(note)}{' · ' if note else ''}predict_packet() returned
                <span class="qlog-mono">"{html.escape(result['label'])}"</span>
                · {classifier_name(model_version())} classifier{html.escape(source)}</div></div>
                <div class="qlog-reveal" style="margin-top:18px">
                <div class="qlog-label">Model confidence</div>
                {confidence_rows(result.get('proba') or {result['label']: 1.0}, result['label'])}
                <div class="qlog-note" style="margin-top:6px">How strongly the model's trees voted for each
                class. Packets per second, duration and packet size weigh most.</div></div>
                <div class="qlog-reveal" style="margin-top:18px">
                <div class="qlog-label">Submitted packet</div>
                <div style="margin-bottom:12px">{html.escape(describe(v))}</div>
                <dl class="qlog-kv">{rows}</dl></div>""")


# ---------- Tab 3: CSV CAPTURE ----------
@st.cache_data(show_spinner="Analyzing packets...")
def run_analysis(data: bytes, version: float):
    """version is the model file's time, so a retrained model is never served stale results."""
    return analyze_log(pd.read_csv(io.BytesIO(data)))


def parse_times(values):
    """Dates and times as naive timestamps; plain numbers are read as seconds."""
    if pd.api.types.is_numeric_dtype(values):  # e.g. Wireshark's relative "Time" in seconds
        unit = "ms" if values.abs().max() > 1e11 else "s"
        return pd.to_datetime(values, unit=unit, errors="coerce")
    parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    return parsed.dt.tz_localize(None)


def find_time_column(df):
    """A timestamp column that parses for at least 90% of rows, or None."""
    for column in df.columns:
        if str(column).strip().lower() in TIME_COLUMNS:
            try:
                parsed = parse_times(df[column])
            except (ValueError, TypeError, OverflowError):
                continue
            if parsed.notna().mean() >= 0.9 and parsed.nunique() > 1:
                return column, parsed
    return None, None


def metric_card(column, name, value, note, color, total=None):
    """A big number; with total, a bar shows its share of all packets."""
    share = ""
    if total:
        share = f'<div class="share"><div style="width:{value / total:.1%}"></div></div>'
        note = f"{note} · {value / total:.1%}"
    column.html(f"""<div class="qlog-metric qlog-reveal" style="--accent:{color}"><div class="name">{name}</div>
        <div class="value" style="color:{color}">{value:,}</div><div class="note">{note}</div>{share}</div>""")


def prediction_chart(result):
    counts = (result["prediction"].value_counts().rename_axis("class")
              .reset_index(name="packets"))
    counts["status"] = counts["class"].map(lambda c: "Normal" if c == "normal" else "Flagged")
    bars = alt.Chart(counts).mark_bar(cornerRadiusEnd=4, height=30).encode(
        y=alt.Y("class:N", sort=alt.EncodingSortField("packets", order="descending"), title=None),
        x=alt.X("packets:Q", title="Packets", axis=alt.Axis(format="d", tickMinStep=1)),
        color=alt.Color("status:N", scale=alt.Scale(domain=["Normal", "Flagged"], range=[CYAN, AMBER]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["class", "packets"])
    text = bars.mark_text(align="left", dx=6, color=TEXT, fontSize=15).encode(text="packets:Q")
    return ((bars + text).properties(height=max(510, 52 * len(counts)))
            .configure(background="transparent")
            .configure_axis(labelColor=TEXT, titleColor=MUTED, gridColor=LINE, domainColor=LINE,
                            labelFontSize=15, titleFontSize=14, labelFont="monospace")
            .configure_legend(labelColor=TEXT, labelFontSize=14)
            .configure_view(stroke=None))


def color_prediction(value):
    return f"color: {CYAN}" if value == "normal" else f"color: {AMBER}; font-weight: 700"


def color_status(value):
    return f"color: {MUTED}" if value == "clear" else f"color: {AMBER}; font-weight: 700"


def load_capture():
    """Returns (file bytes, display name, is_sample) or (None, None, None)."""
    source = st.segmented_control("Data source", ["Upload a CSV", "Synthetic sample"],
                                  default="Upload a CSV", key="csv_source")
    if source == "Synthetic sample":
        if not os.path.exists(DATASET_FILE):
            make_dataset(DATASET_FILE)
        with open(DATASET_FILE, "rb") as handle:
            return handle.read(), os.path.basename(DATASET_FILE), True
    uploaded = st.file_uploader("CSV log file", type="csv", key="csv_file")
    if uploaded is None:
        return None, None, None
    return uploaded.getvalue(), uploaded.name, False


def tab_csv_capture():
    if ML_ERROR:
        st.error(f"The packet classifier could not load: {ML_ERROR}")
        return
    with panel("csv_source"):
        label("Capture file", meta="CSV · one packet per row")
        data, name, is_sample = load_capture()
        st.html("<div class='qlog-note'>Required columns: <span class='qlog-mono'>"
                f"{', '.join(FEATURES)}</span>. Protocol must be TCP, UDP or ICMP.</div>")
    if data is None:
        with panel("csv_empty"):
            label("Packet log", meta="no data")
            st.html("<div class='qlog-empty'>No capture loaded. Upload a CSV log or choose "
                    "Synthetic sample to analyze 2,000 rule-generated packets.</div>")
        return

    try:
        raw = pd.read_csv(io.BytesIO(data))
    except Exception as error:
        st.error(f"Could not read {name} as a CSV file: {error}")
        return
    missing = [c for c in FEATURES if c not in raw.columns]
    if raw.empty:
        st.error(f"{name} has a header but no packet rows.")
        return
    if missing:
        st.error(f"{name} is missing required columns: {', '.join(missing)}. "
                 f"Found columns: {', '.join(map(str, raw.columns))}.")
        return
    try:
        result = run_analysis(data, model_version())
    except Exception as error:  # bad values are ValueError; anything else is still shown, not crashed
        st.error(f"{name} could not be analyzed: {error}")
        return

    if is_sample:
        st.html("<span class='qlog-sample'>SYNTHETIC SAMPLE</span> "
                "<span class='qlog-note'>packets.csv, rule-generated by make_dataset.py, not real traffic</span>")
    else:
        st.html(f"<span class='qlog-note'>Uploaded file: <span class='qlog-mono'>{html.escape(name)}</span></span>")

    view = result
    time_column, parsed = find_time_column(result)
    if time_column is not None:
        start, end = parsed.min().to_pydatetime(), parsed.max().to_pydatetime()
        if end - start < timedelta(seconds=2):  # the slider moves in whole seconds
            time_column = None
    if time_column is not None:
        step = max(timedelta(seconds=1), timedelta(seconds=round((end - start).total_seconds() / 200)))
        relative = start.year == 1970  # seconds from the start of a capture, not a calendar date
        with panel("csv_time"):
            label(f"Time range · {time_column}")
            chosen = st.slider("Time range", min_value=start, max_value=end, value=(start, end),
                               step=step, format="HH:mm:ss" if relative else "YYYY-MM-DD HH:mm:ss",
                               label_visibility="collapsed")
            view = result[(parsed >= chosen[0]) & (parsed <= chosen[1])]
            st.html(f"<div class='qlog-note'>{len(view):,} of {len(result):,} packets in the selected range.</div>")

    flagged_mask = view["prediction"] != "normal"
    m1, m2, m3 = st.columns(3)
    metric_card(m1, "Total packets", len(view), "rows analyzed", TEXT)
    metric_card(m2, "Normal", int((~flagged_mask).sum()), "predicted normal", CYAN, len(view))
    metric_card(m3, "Flagged", int(flagged_mask.sum()), "dos, port_scan or brute_force", AMBER, len(view))

    if view.empty:
        st.info("No packets in the selected time range.")
        return
    chart_column, table_column = st.columns([1, 2], gap="medium")
    with chart_column, panel("csv_chart"):
        label("Predictions by class", meta=f"{view['prediction'].nunique()} classes")
        st.altair_chart(prediction_chart(view), width="stretch", theme=None)

    with table_column, panel("csv_table"):
        choice = st.session_state.get("csv_filter") or "All"
        table = view
        if choice == "Normal":
            table = view[~flagged_mask]
        elif choice == "Flagged":
            table = view[flagged_mask]
        label("Packet log", meta=f"showing {len(table):,} of {len(view):,}")
        top, button = st.columns([1.4, 1])
        top.segmented_control("Show", ["All", "Normal", "Flagged"], default="All",
                              key="csv_filter", label_visibility="collapsed")
        button.download_button("Download predictions (CSV)", result.to_csv(index=False).encode("utf-8"),
                               file_name="qlog_predictions.csv", mime="text/csv",
                               width="stretch")
        status = table["prediction"].map(lambda c: "clear" if c == "normal" else "FLAGGED")
        ordered = table[["prediction"] + [c for c in table.columns if c != "prediction"]]
        ordered.insert(0, "status", status)
        st.dataframe(ordered.style.map(color_prediction, subset=["prediction"])
                     .map(color_status, subset=["status"]),
                     hide_index=True, width="stretch", height=430)
        st.html(f"<div class='qlog-note'>The download holds all {len(result):,} rows with their "
                f"prediction (no status column).</div>")


# ---------- Main ----------
def main():
    setup_page()
    header()
    message_tab, packet_tab, csv_tab = st.tabs(["MESSAGE LAB", "PACKET CHECK", "CSV CAPTURE"])
    with message_tab:
        tab_message_lab()
    with packet_tab:
        tab_packet_check()
    with csv_tab:
        tab_csv_capture()
    st.html(f"<div class='qlog-note' style='margin-top:28px;border-top:1px solid {LINE};padding-top:10px'>"
            "Demo scope: message encryption and offline packet and CSV analysis. Firewall enforcement, "
            "live monitoring and OS telemetry are not part of this build.</div>")


main()
