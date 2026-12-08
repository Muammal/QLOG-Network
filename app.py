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
    import attack_map
    ML_ERROR = None
except Exception as error:  # usually: scikit-learn or pandas is missing
    ML_ERROR = f"{type(error).__name__}: {error}"

NAVY, PANEL, STRIP, RAISED = "#0B1220", "#131E30", "#0F1828", "#1A2436"
LINE = "#223049"                      # chart grid and axis lines
HAIR = "rgba(236,240,246,.08)"        # panel and box borders
CYAN, VIOLET, AMBER = "#50D5F2", "#A78BFA", "#FFB65C"  # normal, encryption, flagged
TEXT, MUTED, FAINT = "#ECF0F6", "#A6AEBD", "#7C8598"   # primary, secondary, muted text
MONO = '"Cascadia Mono", Consolas, ui-monospace, monospace'
EASE = "cubic-bezier(0.22, 1, 0.36, 1)"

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
    .stApp {{ background: {NAVY}; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 48px; padding-bottom: 32px; max-width: 1600px; }}
    /* panels: one surface step above the page and a hairline, nothing else */
    div[class*="st-key-panel_"], div[class*="st-key-cipher_"] {{
        background: {PANEL}; border-radius: 12px; border-color: {HAIR} !important; }}
    div[class*="st-key-cipher_"] {{ border-color: rgba(167,139,250,.4) !important; }}
    /* title strip across the top of a panel (17px is Streamlit's own panel padding) */
    .qlog-title {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
        margin: -17px -17px 4px; padding: 12px 17px; background: {STRIP};
        border-bottom: 1px solid {HAIR}; border-radius: 12px 12px 0 0;
        font-size: .9rem; font-weight: 600; color: {TEXT}; }}
    .qlog-title b {{ font-family: {MONO}; font-weight: 400; color: {FAINT}; margin-right: 8px; }}
    .qlog-title .meta {{ font-size: .8rem; font-weight: 400; color: {FAINT}; }}
    .qlog-title.violet {{ color: {VIOLET}; background: rgba(167,139,250,.06);
        border-bottom-color: rgba(167,139,250,.24); }}
    /* tabs: names, not shouting */
    button[data-baseweb="tab"] p {{ font-size: 1rem; font-weight: 500; }}
    /* primary action: off-white with dark text; the hues stay for meaning */
    button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
        background: {TEXT} !important; border-color: {TEXT} !important;
        transition: background-color .15s {EASE}, transform .12s {EASE}; }}
    button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
        background: #FFFFFF !important; border-color: #FFFFFF !important; }}
    button[data-testid="stBaseButton-primary"]:active, button[data-testid="stBaseButton-primaryFormSubmit"]:active {{
        transform: scale(.98); }}
    button[data-testid="stBaseButton-primary"] *, button[data-testid="stBaseButton-primaryFormSubmit"] * {{
        color: {NAVY} !important; font-weight: 600; }}
    .qlog-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 24px;
        flex-wrap: wrap; padding-bottom: 16px; margin-bottom: 4px; border-bottom: 1px solid {HAIR}; }}
    .qlog-brand {{ font-size: 1.6rem; font-weight: 600; color: {TEXT}; line-height: 1.15; }}
    .qlog-sub {{ color: {MUTED}; font-size: 1rem; margin-top: 4px; }}
    .qlog-status {{ display: flex; gap: 24px; flex-wrap: wrap; font-size: .85rem; color: {MUTED}; }}
    .qlog-status i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        margin-right: 8px; vertical-align: 1px; }}
    .qlog-label {{ font-size: .85rem; font-weight: 500; color: {MUTED}; margin-bottom: 8px; }}
    .qlog-mono {{ font-family: {MONO}; font-variant-numeric: tabular-nums; }}
    .qlog-box {{ font-family: {MONO}; font-size: 1.05rem; background: {NAVY}; border: 1px solid {HAIR};
        border-radius: 8px; padding: 12px 16px; word-break: break-all; color: {TEXT}; min-height: 52px; }}
    .qlog-box.violet {{ border-color: rgba(167,139,250,.35); color: #D9CCFF; }}
    .qlog-empty {{ color: {MUTED}; font-size: 1rem; padding: 16px 0; }}
    .qlog-arrow {{ color: {FAINT}; font-size: 1.6rem; text-align: center; padding-top: 88px; }}
    .qlog-reveal {{ animation: qlogReveal .3s {EASE} both; }}
    @keyframes qlogReveal {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
    @media (prefers-reduced-motion: reduce) {{ .qlog-reveal {{ animation: none; }} }}
    .qlog-verdict {{ border-radius: 8px; padding: 20px 24px; border: 1px solid {HAIR}; background: {NAVY}; }}
    .qlog-verdict .tag {{ font-size: .95rem; font-weight: 500; }}
    .qlog-verdict .big {{ font-family: {MONO}; font-size: 2.8rem; font-weight: 500; line-height: 1.1; margin: 8px 0; }}
    .qlog-verdict.ok {{ border-color: rgba(80,213,242,.4); }}
    .qlog-verdict.ok .tag, .qlog-verdict.ok .big {{ color: {CYAN}; }}
    .qlog-verdict.flag {{ border-color: rgba(255,182,92,.5); background: rgba(255,182,92,.06); }}
    .qlog-verdict.flag .tag, .qlog-verdict.flag .big {{ color: {AMBER}; }}
    .qlog-kv {{ margin: 0; padding: 0; display: grid; grid-template-columns: max-content 1fr; gap: 8px 24px; }}
    .qlog-kv dt {{ color: {MUTED}; }}
    .qlog-kv dd {{ margin: 0; font-family: {MONO}; color: {TEXT}; }}
    .qlog-metric {{ background: {PANEL}; border: 1px solid {HAIR}; border-radius: 12px; padding: 16px 20px; }}
    .qlog-metric .name {{ color: {MUTED}; font-size: .9rem; font-weight: 500; }}
    .qlog-metric .value {{ font-size: 2.6rem; font-weight: 500; line-height: 1.2; margin: 4px 0;
        font-variant-numeric: tabular-nums; }}
    .qlog-metric .note {{ color: {FAINT}; font-size: .85rem; }}
    .qlog-note {{ color: {MUTED}; font-size: .9rem; }}
    .qlog-sample {{ display: inline-block; border: 1px solid rgba(167,139,250,.35); color: #D9CCFF;
        border-radius: 6px; padding: 2px 8px; font-size: .85rem; font-weight: 500; margin-right: 8px; }}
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
        crypto = f'<span><i style="background:{AMBER}"></i>Crypto backend unavailable</span>'
    else:
        crypto = f'<span><i style="background:{VIOLET}"></i>Qiskit {qiskit.__version__}, local simulator</span>'
    if ML_ERROR:
        ml = f'<span><i style="background:{AMBER}"></i>Classifier unavailable</span>'
    else:
        ml = f'<span><i style="background:{CYAN}"></i>{classifier_name(model_version())} classifier</span>'
    st.html(f"""<div class="qlog-head">
      <div><div class="qlog-brand">QLOG Network Lab</div>
      <div class="qlog-sub">Encrypt a message with a quantum key, then check packets and capture files for attacks</div></div>
      <div class="qlog-status">{crypto}{ml}</div>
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
                st.html("<div class='qlog-note'>Eight qubits go through a Hadamard gate and are measured "
                        "once per byte of the message. The key is XORed with the message, a one-time pad.</div>")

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
                st.html("<div class='qlog-empty'>Waiting for a message</div>")
        ar1.html("<div class='qlog-arrow'>→</div>")
        with s2, st.container(border=True, key="cipher_stage"):
            label("Ciphertext", step="2", violet=True)
            if crypto:
                st.html(f"<div class='qlog-box violet qlog-reveal'>{crypto['cipher']}</div>")
                st.html(f"<div class='qlog-label' style='margin-top:12px'>One-time key, kept secret</div>"
                        f"<div class='qlog-box qlog-reveal' style='font-size:.95rem'>{crypto['key']}</div>")
            else:
                st.html("<div class='qlog-empty'>Press Encrypt to make a quantum key</div>")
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
                        f"{'Matches the original' if match else 'Does not match the original'}</div>")
            else:
                st.html("<div class='qlog-empty'>Decrypt with the same key to get the text back</div>")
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
        color = (CYAN if name == "normal" else AMBER) if name == chosen else FAINT
        rows.append(f"""<div style="display:grid;grid-template-columns:9.5rem 1fr 3.4rem;gap:10px;
            align-items:center;margin:4px 0"><span class="qlog-mono" style="color:{color}">{html.escape(name)}</span>
            <div style="background:{NAVY};border:1px solid {HAIR};border-radius:4px;height:12px">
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
                "class, or type your own values</div>")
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
            tag = "Flagged, possible attack" if flagged else "Clear, normal traffic"
            v = result["values"]
            rows = "".join(f"<dt>{name}</dt><dd>{html.escape(str(v[key]))}</dd>" for name, key in [
                ("Packet size", "packet_size"), ("Protocol", "protocol"), ("Source port", "src_port"),
                ("Destination port", "dst_port"), ("Packets per second", "packets_per_sec"),
                ("Duration (ms)", "duration_ms"), ("SYN flag", "syn_flag")])
            rows = rows.replace("<dt>SYN flag</dt><dd>1</dd>", "<dt>SYN flag</dt><dd>1 (set)</dd>")
            rows = rows.replace("<dt>SYN flag</dt><dd>0</dd>", "<dt>SYN flag</dt><dd>0 (not set)</dd>")
            source = (f"Values from the {result['preset']} preset" if result["preset"]
                      else "Your own values")
            note = CLASS_NOTES.get(result["label"], "")
            st.html(f"""<div class="qlog-verdict {kind} qlog-reveal">
                <div class="tag">{tag}</div>
                <div class="big qlog-mono">{html.escape(result['label'])}</div>
                <div class="qlog-note">{html.escape(note.capitalize())}{'. ' if note else ''}{html.escape(source)}.
                <span class="qlog-mono">predict_packet()</span> returned
                <span class="qlog-mono">"{html.escape(result['label'])}"</span>.</div></div>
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


def metric_card(column, name, value, note, color):
    column.html(f"""<div class="qlog-metric qlog-reveal"><div class="name">{name}</div>
        <div class="value" style="color:{color}">{value:,}</div><div class="note">{note}</div></div>""")


def prediction_chart(result):
    counts = (result["prediction"].value_counts().rename_axis("class")
              .reset_index(name="packets"))
    classes = list(counts["class"])
    palette = [CYAN if c == "normal" else attack_map.CLASS_COLORS.get(c, attack_map.OTHER_COLOR)
               for c in classes]
    bars = alt.Chart(counts).mark_bar(cornerRadiusEnd=3, height=28).encode(
        y=alt.Y("class:N", sort=alt.EncodingSortField("packets", order="descending"), title=None),
        x=alt.X("packets:Q", title="Packets", axis=alt.Axis(format="d", tickMinStep=1)),
        color=alt.Color("class:N", scale=alt.Scale(domain=classes, range=palette), legend=None),
        tooltip=["class", "packets"])
    text = bars.mark_text(align="left", dx=6, color=TEXT, fontSize=15).encode(text="packets:Q")
    return ((bars + text).properties(height=max(510, 52 * len(counts)))
            .configure(background="transparent")
            .configure_axis(labelColor=MUTED, titleColor=FAINT, gridColor=LINE, domainColor=LINE,
                            tickColor=LINE, labelFontSize=15, titleFontSize=13, titleFontWeight=400,
                            labelFont="Cascadia Mono, Consolas, monospace")
            .configure_view(stroke=None))


def color_prediction(value):
    return f"color: {CYAN}" if value == "normal" else f"color: {AMBER}; font-weight: 600"


def color_status(value):
    return f"color: {FAINT}" if value == "clear" else f"color: {AMBER}; font-weight: 600"


def attack_map_panel(view):
    """Animated replay of the flagged packets; the origins are simulated, the counts are real."""
    flagged = int((view["prediction"] != "normal").sum())
    with panel("csv_map"):
        label("Attack map", meta=f"simulated replay of {flagged:,} flagged packets")
        target = st.session_state.get("map_target", "Baghdad")
        st.iframe(attack_map.render(view, target, height=440), height=448)
        note, choose = st.columns([3, 1], vertical_alignment="center")
        note.html("<div class='qlog-note'>A capture file has no IP addresses, so each route's starting "
                  "city is simulated. The attack type and the number of routes come from the analysis.</div>")
        choose.selectbox("Target", list(attack_map.TARGETS), key="map_target")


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
        label("Capture file", meta="one packet per row")
        data, name, is_sample = load_capture()
        st.html("<div class='qlog-note'>Required columns: <span class='qlog-mono'>"
                f"{', '.join(FEATURES)}</span>. Protocol is TCP, UDP or ICMP.</div>")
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
        st.html("<span class='qlog-sample'>Synthetic sample</span>"
                "<span class='qlog-note'>packets.csv, made by make_dataset.py from rules, not real traffic</span>")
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
            label("Time range", meta=f"from the {time_column} column")
            chosen = st.slider("Time range", min_value=start, max_value=end, value=(start, end),
                               step=step, format="HH:mm:ss" if relative else "YYYY-MM-DD HH:mm:ss",
                               label_visibility="collapsed")
            view = result[(parsed >= chosen[0]) & (parsed <= chosen[1])]
            st.html(f"<div class='qlog-note'>{len(view):,} of {len(result):,} packets in the selected range.</div>")

    flagged_mask = view["prediction"] != "normal"
    m1, m2, m3 = st.columns(3)
    total, flagged_count = len(view), int(flagged_mask.sum())
    share = (lambda n: f"{n / total:.1%} of packets") if total else (lambda n: "no packets")
    metric_card(m1, "Total packets", total, "rows analyzed", TEXT)
    metric_card(m2, "Normal", total - flagged_count, share(total - flagged_count), CYAN)
    metric_card(m3, "Flagged", flagged_count, share(flagged_count) + ", dos, port_scan or brute_force", AMBER)

    if view.empty:
        st.info("No packets in the selected time range.")
        return
    attack_map_panel(view)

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
        status = table["prediction"].map(lambda c: "clear" if c == "normal" else "flagged")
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
    message_tab, packet_tab, csv_tab = st.tabs(["Message Lab", "Packet Check", "CSV Capture"])
    with message_tab:
        tab_message_lab()
    with packet_tab:
        tab_packet_check()
    with csv_tab:
        tab_csv_capture()
    st.html(f"<div class='qlog-note' style='margin-top:32px;border-top:1px solid {HAIR};padding-top:12px'>"
            "This build covers message encryption and offline packet and CSV analysis. Firewall "
            "enforcement, live monitoring and OS telemetry are not part of it.</div>")


main()
