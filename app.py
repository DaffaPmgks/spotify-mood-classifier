# ============================================================
# STREAMLIT APP - Spotify Mood Classifier
# Model: Random Forest | Akurasi: 75.54%
# ============================================================

import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Spotify Mood Classifier",
    page_icon="🎵",
    layout="wide",
)

# ── CUSTOM CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0f0f1a;
    }

    /* Header utama */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 20px;
        padding: 40px;
        margin-bottom: 32px;
        border: 1px solid rgba(108, 99, 255, 0.3);
        text-align: center;
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 8px 0;
        letter-spacing: -1px;
    }
    .main-header p {
        color: rgba(255,255,255,0.6);
        font-size: 1rem;
        margin: 0;
    }

    /* Badge akurasi */
    .badge-row {
        display: flex;
        justify-content: center;
        gap: 12px;
        margin-top: 20px;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(108, 99, 255, 0.15);
        border: 1px solid rgba(108, 99, 255, 0.4);
        border-radius: 50px;
        padding: 6px 18px;
        color: #a09cff;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Kartu mood */
    .mood-result {
        border-radius: 20px;
        padding: 40px 32px;
        text-align: center;
        margin: 24px 0;
        position: relative;
        overflow: hidden;
    }
    .mood-happy     { background: linear-gradient(135deg, #f9a825 0%, #ff6584 100%); }
    .mood-sad       { background: linear-gradient(135deg, #2196F3 0%, #6C63FF 100%); }
    .mood-energetic { background: linear-gradient(135deg, #00BFA5 0%, #69F0AE 100%); }
    .mood-calm      { background: linear-gradient(135deg, #7B1FA2 0%, #42A5F5 100%); }

    .mood-emoji  { font-size: 3.5rem; margin-bottom: 8px; display: block; }
    .mood-label  { font-size: 2.2rem; font-weight: 800; color: white; margin: 0; }
    .mood-desc   { font-size: 0.95rem; color: rgba(255,255,255,0.85); margin-top: 10px; }

    /* Kartu section */
    .section-card {
        background: #1a1a2e;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }
    .section-title {
        font-size: 0.75rem;
        font-weight: 700;
        color: #6C63FF;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 16px;
    }

    /* Slider */
    .stSlider > div > div > div {
        background: #6C63FF !important;
    }

    /* Tombol prediksi */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #a09cff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 32px !important;
        font-size: 1rem !important;
        font-weight: 700 !important;
        width: 100% !important;
        cursor: pointer !important;
        transition: opacity 0.2s !important;
        letter-spacing: 0.5px !important;
    }
    .stButton > button:hover {
        opacity: 0.85 !important;
    }

    /* Probability bar */
    .prob-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 14px;
    }
    .prob-label {
        width: 90px;
        font-size: 0.85rem;
        color: #ccc;
        font-weight: 600;
    }
    .prob-bar-bg {
        flex: 1;
        background: rgba(255,255,255,0.08);
        border-radius: 50px;
        height: 10px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 50px;
        transition: width 0.5s ease;
    }
    .prob-pct {
        width: 45px;
        text-align: right;
        font-size: 0.85rem;
        color: #aaa;
        font-weight: 600;
    }

    /* Tabel fitur */
    .feat-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    .feat-table td {
        padding: 8px 12px;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        color: #ccc;
    }
    .feat-table td:first-child {
        color: #888;
        width: 50%;
    }
    .feat-table tr:last-child td {
        border-bottom: none;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #12121f !important;
        border-right: 1px solid rgba(255,255,255,0.05) !important;
    }

    /* Sembunyikan elemen bawaan Streamlit */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── KONSTANTA ────────────────────────────────────────────────
MOOD_EMOJI = {
    "Happy"    : "😄",
    "Sad"      : "😢",
    "Energetic": "⚡",
    "Calm"     : "😌",
}
MOOD_DESC = {
    "Happy"    : "Lagu ini berenergi positif dan membuat suasana hati menjadi baik.",
    "Sad"      : "Lagu ini memiliki nuansa melankolis dan menyentuh perasaan.",
    "Energetic": "Lagu ini penuh semangat, cocok untuk olahraga atau aktivitas.",
    "Calm"     : "Lagu ini tenang dan menenangkan, cocok untuk relaksasi.",
}
MOOD_CSS = {
    "Happy"    : "mood-happy",
    "Sad"      : "mood-sad",
    "Energetic": "mood-energetic",
    "Calm"     : "mood-calm",
}
MOOD_BAR_COLOR = {
    "Happy"    : "#f9a825",
    "Sad"      : "#6C63FF",
    "Energetic": "#00BFA5",
    "Calm"     : "#7B1FA2",
}

FEATURES = [
    "danceability", "acousticness", "instrumentalness",
    "liveness", "speechiness", "tempo", "loudness",
    "mode", "time_signature", "popularity",
]

# ── LOAD MODEL ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model  = joblib.load("mood_model_compressed.pkl")
        scaler = joblib.load("mood_scaler.pkl")
        le     = joblib.load("mood_label_encoder.pkl")
        return model, scaler, le
    except FileNotFoundError as e:
        st.error(f"File model tidak ditemukan: {e}")
        return None, None, None

model, scaler, le = load_model()

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="padding: 8px 0 24px 0;">
    <div style="font-size:1.2rem; font-weight:800; color:#fff; margin-bottom:4px;">
        Spotify Mood Classifier
    </div>
    <div style="font-size:0.78rem; color:#6C63FF; font-weight:600; letter-spacing:1px;">
        UTS PROYEK DATA MINING
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.7rem;color:#555;font-weight:700;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;'>Model Info</div>", unsafe_allow_html=True)
    st.markdown("""
<div style='font-size:0.85rem;color:#aaa;line-height:2;'>
    <span style='color:#555;'>Algoritma</span><br>
    <span style='color:#fff;font-weight:600;'>Random Forest</span><br><br>
    <span style='color:#555;'>Dataset</span><br>
    <span style='color:#fff;font-weight:600;'>Spotify Tracks (Kaggle)</span><br><br>
    <span style='color:#555;'>Akurasi</span><br>
    <span style='color:#6C63FF;font-weight:700;font-size:1.1rem;'>75.54%</span><br><br>
    <span style='color:#555;'>Jumlah Fitur</span><br>
    <span style='color:#fff;font-weight:600;'>10 Fitur Audio</span>
</div>
""", unsafe_allow_html=True)

    st.divider()
    st.markdown("<div style='font-size:0.7rem;color:#555;font-weight:700;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;'>Kelas Mood</div>", unsafe_allow_html=True)
    for mood, emoji in MOOD_EMOJI.items():
        st.markdown(f"<div style='font-size:0.85rem;color:#aaa;margin-bottom:6px;'>{emoji} <span style='color:#fff;font-weight:600;'>{mood}</span></div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("<div style='font-size:0.7rem;color:#555;font-weight:700;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;'>Panduan Fitur</div>", unsafe_allow_html=True)
    guide = {
        "Danceability" : "Seberapa cocok untuk menari (0–1)",
        "Acousticness" : "Tingkat akustik lagu (0–1)",
        "Instrumentalness": "Seberapa instrumental (0–1)",
        "Liveness"     : "Terdengar live/rekaman (0–1)",
        "Speechiness"  : "Kandungan kata-kata (0–1)",
        "Tempo"        : "Kecepatan lagu (BPM)",
        "Loudness"     : "Kekerasan suara (dB)",
        "Mode"         : "Mayor (1) atau Minor (0)",
        "Time Signature": "Birama lagu (3 atau 4)",
        "Popularity"   : "Popularitas lagu (0–100)",
    }
    for k, v in guide.items():
        st.markdown(f"<div style='margin-bottom:8px;'><span style='color:#fff;font-size:0.82rem;font-weight:600;'>{k}</span><br><span style='color:#555;font-size:0.78rem;'>{v}</span></div>", unsafe_allow_html=True)

# ── HEADER ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>Spotify Mood Classifier</h1>
    <p>Masukkan fitur audio lagu untuk mengetahui mood menggunakan model Random Forest</p>
    <div class="badge-row">
        <span class="badge">Random Forest</span>
        <span class="badge">Akurasi 75.54%</span>
        <span class="badge">4 Kelas Mood</span>
        <span class="badge">Spotify Dataset</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── PRESET ───────────────────────────────────────────────────
st.markdown("<div class='section-title'>Coba Preset</div>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)

presets = {
    "Happy": dict(danceability=0.80, acousticness=0.10, instrumentalness=0.02,
                  liveness=0.12, speechiness=0.06, tempo=128.0, loudness=-5.0,
                  mode=1, time_signature=4, popularity=80),
    "Sad": dict(danceability=0.30, acousticness=0.75, instrumentalness=0.10,
                liveness=0.08, speechiness=0.04, tempo=72.0, loudness=-14.0,
                mode=0, time_signature=4, popularity=45),
    "Energetic": dict(danceability=0.65, acousticness=0.05, instrumentalness=0.00,
                      liveness=0.20, speechiness=0.08, tempo=155.0, loudness=-3.5,
                      mode=1, time_signature=4, popularity=75),
    "Calm": dict(danceability=0.45, acousticness=0.65, instrumentalness=0.35,
                 liveness=0.09, speechiness=0.03, tempo=88.0, loudness=-12.0,
                 mode=1, time_signature=3, popularity=55),
}

selected_preset = None
with col1:
    if st.button("Happy"): selected_preset = "Happy"
with col2:
    if st.button("Sad"): selected_preset = "Sad"
with col3:
    if st.button("Energetic"): selected_preset = "Energetic"
with col4:
    if st.button("Calm"): selected_preset = "Calm"

vals = presets[selected_preset] if selected_preset else {
    "danceability": 0.60, "acousticness": 0.20, "instrumentalness": 0.05,
    "liveness": 0.12, "speechiness": 0.06, "tempo": 120.0, "loudness": -7.0,
    "mode": 1, "time_signature": 4, "popularity": 60
}

# ── INPUT ────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>Input Fitur Audio</div>", unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    danceability     = st.slider("Danceability",     0.0, 1.0,   float(vals["danceability"]),     0.01)
    acousticness     = st.slider("Acousticness",     0.0, 1.0,   float(vals["acousticness"]),     0.01)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0,   float(vals["instrumentalness"]), 0.01)
    liveness         = st.slider("Liveness",         0.0, 1.0,   float(vals["liveness"]),         0.01)
    speechiness      = st.slider("Speechiness",      0.0, 1.0,   float(vals["speechiness"]),      0.01)
    st.markdown("</div>", unsafe_allow_html=True)

with col_b:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    tempo          = st.slider("Tempo (BPM)",    50.0, 220.0, float(vals["tempo"]),         1.0)
    loudness       = st.slider("Loudness (dB)", -60.0, 0.0,   float(vals["loudness"]),       0.5)
    popularity     = st.slider("Popularity",    0,     100,   int(vals["popularity"]),       1)
    mode           = st.selectbox("Mode", [0, 1], index=int(vals["mode"]),
                                  format_func=lambda x: "Minor (0)" if x == 0 else "Mayor (1)")
    time_signature = st.selectbox("Time Signature", [3, 4],
                                  index=[3, 4].index(int(vals["time_signature"])),
                                  format_func=lambda x: f"{x}/4")
    st.markdown("</div>", unsafe_allow_html=True)

# ── PREDIKSI ─────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("Prediksi Mood", type="primary", use_container_width=True)

if predict_btn:
    if model is None:
        st.error("Model tidak tersedia. Pastikan file .pkl ada di folder yang sama.")
    else:
        input_data = np.array([[
            danceability, acousticness, instrumentalness,
            liveness, speechiness, tempo, loudness,
            mode, time_signature, popularity
        ]])
        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        proba        = model.predict_proba(input_scaled)[0]
        mood_label   = le.inverse_transform([prediction])[0]

        css   = MOOD_CSS.get(mood_label, "mood-calm")
        emoji = MOOD_EMOJI.get(mood_label, "")
        desc  = MOOD_DESC.get(mood_label, "")

        # ── Hasil Mood ───────────────────────────────────────
        col_res, col_prob = st.columns([1, 1])

        with col_res:
            st.markdown(f"""
<div class="mood-result {css}">
    <span class="mood-emoji">{emoji}</span>
    <div class="mood-label">{mood_label}</div>
    <div class="mood-desc">{desc}</div>
</div>
""", unsafe_allow_html=True)

        # ── Probabilitas ─────────────────────────────────────
        with col_prob:
            st.markdown("<div class='section-card' style='height:100%;'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Probabilitas</div>", unsafe_allow_html=True)

            proba_df = pd.DataFrame({
                "Mood": le.classes_,
                "Prob": (proba * 100).round(1),
            }).sort_values("Prob", ascending=False)

            for _, row in proba_df.iterrows():
                m     = row["Mood"]
                p     = row["Prob"]
                color = MOOD_BAR_COLOR.get(m, "#6C63FF")
                st.markdown(f"""
<div class="prob-row">
    <div class="prob-label">{m}</div>
    <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width:{p}%; background:{color};"></div>
    </div>
    <div class="prob-pct">{p}%</div>
</div>
""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Detail Fitur ─────────────────────────────────────
        with st.expander("Lihat Detail Fitur Input"):
            feat_vals = [
                danceability, acousticness, instrumentalness,
                liveness, speechiness, round(tempo, 1),
                round(loudness, 2), mode, time_signature, popularity
            ]
            rows = "".join([
                f"<tr><td>{f}</td><td style='color:#fff;font-weight:600;text-align:right;'>{v}</td></tr>"
                for f, v in zip(FEATURES, feat_vals)
            ])
            st.markdown(f"<table class='feat-table'>{rows}</table>", unsafe_allow_html=True)

# ── FOOTER ───────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 32px 0 16px 0;
     color: rgba(255,255,255,0.2); font-size:0.78rem;'>
    Proyek UTS ST167 — Proyek Data Mining &nbsp;|&nbsp;
    Universitas AMIKOM Yogyakarta &nbsp;|&nbsp; TA 2025/2026
</div>
""", unsafe_allow_html=True)