import streamlit as st
import pandas as pd
import numpy as np
import os
import librosa
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dtw import dtw
from tslearn.preprocessing import TimeSeriesResampler
from tslearn.barycenters import dtw_barycenter_averaging_subgradient
from tslearn.metrics import dtw_path
from tqdm import tqdm
import io

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Instrument Classifier · CBR",
    page_icon="🎼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS  — dark editorial aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #e8e3d8;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #2a2a2a;
}
[data-testid="stSidebar"] * { color: #c5bfb0 !important; }

/* Main background */
.main { background-color: #0d0d0d; }
.block-container { padding: 2.5rem 3rem 3rem 3rem; }

/* Title styling */
.cbr-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    letter-spacing: -0.02em;
    color: #e8e3d8;
    margin-bottom: 0;
    line-height: 1.1;
}
.cbr-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    color: #6b6456;
    text-transform: uppercase;
    margin-top: 0.4rem;
    margin-bottom: 2.5rem;
}

/* Divider */
.thin-rule {
    border: none;
    border-top: 1px solid #2a2a2a;
    margin: 1.8rem 0;
}

/* Upload zone */
[data-testid="stFileUploader"] {
    border: 1px dashed #3a3530 !important;
    border-radius: 6px;
    background: #151515 !important;
    padding: 1rem;
}
[data-testid="stFileUploader"]:hover {
    border-color: #c8a96e !important;
}

/* Result card */
.result-card {
    background: #151515;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 2rem 2.2rem;
    margin-bottom: 1.2rem;
}
.result-label {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #c8a96e;
    letter-spacing: -0.01em;
}
.result-badge-unknown {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #888;
    background: #222;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 3px 8px;
    display: inline-block;
    margin-top: 0.3rem;
}
.result-badge-found {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #7db87d;
    background: #162016;
    border: 1px solid #2a4a2a;
    border-radius: 3px;
    padding: 3px 8px;
    display: inline-block;
    margin-top: 0.3rem;
}

/* Score table */
.score-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.6rem;
}
.score-name {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    width: 80px;
    color: #a09a90;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.score-bar-bg {
    flex: 1;
    height: 5px;
    background: #222;
    border-radius: 3px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: #c8a96e;
    transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
}
.score-val {
    font-family: 'DM Mono', monospace;
    font-size: 0.74rem;
    color: #6b6456;
    width: 48px;
    text-align: right;
}

/* Section headers */
.section-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #6b6456;
    margin-bottom: 0.8rem;
    margin-top: 1.6rem;
}

/* Retain form */
.retain-box {
    background: #111;
    border: 1px solid #2a2a2a;
    border-radius: 6px;
    padding: 1.4rem 1.8rem;
    margin-top: 1.2rem;
}

/* Buttons */
.stButton > button {
    background: #c8a96e !important;
    color: #0d0d0d !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    padding: 0.55rem 1.5rem !important;
    font-weight: 500 !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.82 !important;
}
.stButton > button[kind="secondary"] {
    background: transparent !important;
    color: #6b6456 !important;
    border: 1px solid #333 !important;
}

/* Waveform / chart */
[data-testid="stPlotlyChart"], .stImage { border-radius: 6px; }

/* Expander */
.streamlit-expanderHeader {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #6b6456 !important;
}

/* Audio player */
audio { filter: invert(0.88) hue-rotate(180deg); width: 100%; }

/* Info boxes */
.stInfo, [data-testid="stInfo"] {
    background: #161310 !important;
    border: 1px solid #3a3020 !important;
    border-left: 3px solid #c8a96e !important;
    color: #c5bfb0 !important;
    border-radius: 4px !important;
}

/* Success */
.stSuccess, [data-testid="stSuccess"] {
    background: #101810 !important;
    border: 1px solid #2a4a2a !important;
    border-left: 3px solid #7db87d !important;
    color: #a8d4a8 !important;
    border-radius: 4px !important;
}

/* Selectbox */
[data-testid="stSelectbox"] > div { background: #151515 !important; border-color: #2a2a2a !important; }

/* Text input */
[data-testid="stTextInput"] > div > div > input {
    background: #151515 !important;
    border-color: #2a2a2a !important;
    color: #e8e3d8 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PATHS  (adjust to your environment)
# ─────────────────────────────────────────────
root_dir       = '/home/esa/projects/'
output_folder  = f'{root_dir}pp/data/output'
case_folder    = f'{root_dir}pp/data/pp_case-base'
stats_folder   = f'{root_dir}pp/data/template-details'
sr             = 16000
include_terms  = ['keyboard', 'mallet', 'guitar', 'flute']

INSTRUMENT_ICONS = {
    'keyboard': '🎹',
    'mallet':   '🪘',
    'guitar':   '🎸',
    'flute':    '🎶',
    'unknown':  '❓',
}

# ─────────────────────────────────────────────
# LOAD CASE-BASE (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading case base…")
def load_case_base():
    template_list   = []
    template_details = []

    for term in include_terms:
        npz_path = f"{stats_folder}/{term}.npz"
        if not os.path.exists(npz_path):
            st.warning(f"Stats file not found: {npz_path}")
            continue
        template_details.append(np.load(npz_path, allow_pickle=True))

        template_folder = f"{case_folder}/{term}"
        if not os.path.exists(template_folder):
            st.warning(f"Case folder not found: {template_folder}")
            continue
        for filename in os.listdir(template_folder):
            filepath = os.path.join(template_folder, filename)
            template_list.append(np.load(filepath, allow_pickle=True))

    template_df         = pd.DataFrame(template_list)
    template_details_df = pd.DataFrame(template_details)
    return template_df, template_details_df


# ─────────────────────────────────────────────
# DSP / CBR FUNCTIONS
# ─────────────────────────────────────────────
def normalize_mfcc(mfcc):
    mean = mfcc.mean(axis=0, keepdims=True)
    std  = mfcc.std(axis=0, keepdims=True) + 1e-8
    return (mfcc - mean) / std


def align_new_case(mfcc, bary):
    path, _ = dtw_path(bary, mfcc)
    warped, last_i = [], -1
    for (i, j) in path:
        if i != last_i:
            warped.append(mfcc[j])
            last_i = i
    warped  = np.array(warped)
    aligned = TimeSeriesResampler(sz=300).fit_transform([warped])[0]
    return aligned


def extract_templates_for_audio(aligned_mfcc, segment_starts, segment_len=60):
    return [aligned_mfcc[s:s + segment_len] for s in segment_starts]


def template_match(new_case_templates, case_base):
    scores = []
    for case in case_base:
        dtw_scores = []
        for tq, tc in zip(new_case_templates, case):
            tq = np.asarray(tq, dtype=np.float32)
            tc = np.asarray(tc, dtype=np.float32)
            dtw_scores.append(dtw(tq, tc).distance)
        scores.append(np.mean(dtw_scores))
    return min(scores)


def conv_match(new_case, case_base):
    scores = []
    for case in case_base:
        conv_score = []
        for tc in case:
            Lc, Ln = len(tc), len(new_case)
            sims = []
            for start in range(Ln - Lc + 1):
                window = new_case[start:start + Lc]
                num    = np.sum(tc * window)
                den    = np.linalg.norm(tc) * np.linalg.norm(window) + 1e-8
                sims.append(num / den)
            conv_score.append((max(sims) + 1) / 2)
        scores.append(np.mean(conv_score))
    return max(scores)


def retrieve(new_case, template_df, template_details_df, N_compare=40):
    dtw_score, conv_score = [], []

    for term in include_terms:
        load_df  = template_df[template_df["instrument"] == term]["templates"]
        load_df  = load_df.sample(n=min(N_compare, len(load_df)), replace=False, random_state=42)
        case_base = list(load_df)

        bary       = template_details_df.loc[template_details_df["instrument"] == term, "barycenter"].iloc[0]
        timestamps = template_details_df.loc[template_details_df["instrument"] == term, "timestamps"].iloc[0]
        aligned    = align_new_case(new_case, bary)

        new_templates = extract_templates_for_audio(aligned, timestamps)
        dtw_score.append(template_match(new_templates, case_base))
        conv_score.append(conv_match(aligned, case_base))

    dtw_scores = np.array(dtw_score)
    dtw_min, dtw_max = dtw_scores.min(), dtw_scores.max()
    dtw_sim  = 1 - (dtw_scores - dtw_min) / (dtw_max - dtw_min + 1e-8)
    conv_sim = np.array(conv_score)

    results = []
    for i, term in enumerate(include_terms):
        results.append({"instrument": term, "score": float(max(dtw_sim[i], conv_sim[i]))})

    results.sort(key=lambda x: x["score"], reverse=True)
    best  = results[0]
    label = best["instrument"] if best["score"] >= 0.8 else "unknown"

    return results, label


def retain_case(new_case, term, filenum, template_details_df):
    bary       = template_details_df.loc[template_details_df["instrument"] == term, "barycenter"].iloc[0]
    timestamps = template_details_df.loc[template_details_df["instrument"] == term, "timestamps"].iloc[0]
    aligned    = align_new_case(new_case, bary)
    new_templates = extract_templates_for_audio(aligned, timestamps)

    filename = f"{term}_acoustic_{filenum}"
    dst_file = os.path.join(case_folder, term, filename + ".npz")
    if not os.path.exists(dst_file):
        np.savez_compressed(
            dst_file,
            id=filename,
            instrument=term,
            templates=np.array(new_templates, dtype=object)
        )
        return dst_file, True   # saved
    return dst_file, False      # already exists


# ─────────────────────────────────────────────
# WAVEFORM PLOT
# ─────────────────────────────────────────────
def plot_waveform(y, sr):
    t  = np.linspace(0, len(y) / sr, num=len(y))
    fig, ax = plt.subplots(figsize=(8, 1.8))
    fig.patch.set_facecolor('#151515')
    ax.set_facecolor('#151515')
    ax.plot(t, y, color='#c8a96e', linewidth=0.5, alpha=0.85)
    ax.fill_between(t, y, alpha=0.15, color='#c8a96e')
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("time (s)", fontsize=7, color='#6b6456', labelpad=4)
    ax.tick_params(colors='#6b6456', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a2a2a')
    plt.tight_layout(pad=0.4)
    return fig


def plot_mfcc_heatmap(mfcc):
    fig, ax = plt.subplots(figsize=(8, 2.4))
    fig.patch.set_facecolor('#151515')
    ax.set_facecolor('#151515')
    im = ax.imshow(mfcc.T, aspect='auto', origin='lower',
                   cmap='magma', interpolation='nearest')
    ax.set_xlabel("frame", fontsize=7, color='#6b6456', labelpad=4)
    ax.set_ylabel("MFCC coef", fontsize=7, color='#6b6456', labelpad=4)
    ax.tick_params(colors='#6b6456', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a2a2a')
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.ax.tick_params(colors='#6b6456', labelsize=6)
    cb.outline.set_edgecolor('#2a2a2a')
    plt.tight_layout(pad=0.4)
    return fig


def score_bar_html(results):
    html = ""
    for r in results:
        icon  = INSTRUMENT_ICONS.get(r['instrument'], '')
        pct   = r['score'] * 100
        color = '#c8a96e' if r == results[0] else '#4a4540'
        html += f"""
        <div class="score-row">
            <div class="score-name">{icon} {r['instrument']}</div>
            <div class="score-bar-bg">
                <div class="score-bar-fill" style="width:{pct:.1f}%;background:{color};"></div>
            </div>
            <div class="score-val">{pct:.1f}%</div>
        </div>"""
    return html


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.6rem">
        <div style="font-family:'DM Mono',monospace;font-size:0.6rem;letter-spacing:0.2em;
                    text-transform:uppercase;color:#6b6456;margin-bottom:0.5rem">System</div>
        <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;color:#e8e3d8">
            CBR · Instrument
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Retrieval settings</div>', unsafe_allow_html=True)
    N_compare = st.slider("Cases to compare (N)", min_value=5, max_value=100,
                          value=40, step=5, help="How many cases to sample per instrument class")
    threshold = st.slider("Confidence threshold", min_value=0.5, max_value=1.0,
                          value=0.8, step=0.05,
                          help="Score below this returns 'unknown'")

    st.markdown("---")
    st.markdown('<div class="section-header">Paths</div>', unsafe_allow_html=True)
    root_override = st.text_input("Root dir", value=root_dir,
                                  help="Change if your project lives elsewhere")
    if root_override and root_override != root_dir:
        root_dir      = root_override.rstrip('/')+'/'
        output_folder = f'{root_dir}pp/data/output'
        case_folder   = f'{root_dir}pp/data/pp_case-base'
        stats_folder  = f'{root_dir}pp/data/template-details'

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;
                letter-spacing:0.1em;color:#3a3530;margin-top:auto">
        CBR · Acoustic Instrument Classifier<br>
        MFCC · DTW · Conv Matching
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="cbr-title">Instrument Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="cbr-subtitle">Case-Based Reasoning · MFCC · DTW · Convolutional Matching</div>',
            unsafe_allow_html=True)
st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
try:
    template_df, template_details_df = load_case_base()
    n_cases = len(template_df)
    cols_info = st.columns(4)
    for i, term in enumerate(include_terms):
        cnt = len(template_df[template_df["instrument"] == term]) if not template_df.empty else 0
        with cols_info[i]:
            st.markdown(f"""
            <div style="background:#151515;border:1px solid #2a2a2a;border-radius:6px;
                        padding:0.9rem 1rem;text-align:center">
                <div style="font-size:1.3rem">{INSTRUMENT_ICONS[term]}</div>
                <div style="font-family:'DM Mono',monospace;font-size:0.62rem;
                            letter-spacing:0.14em;text-transform:uppercase;
                            color:#6b6456;margin-top:0.3rem">{term}</div>
                <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;
                            color:#c8a96e;line-height:1.1">{cnt}</div>
                <div style="font-family:'DM Mono',monospace;font-size:0.58rem;
                            color:#3a3530">cases</div>
            </div>""", unsafe_allow_html=True)

    case_base_loaded = True
except Exception as e:
    st.error(f"Could not load case base: {e}")
    st.info("Check that your paths in the sidebar and data folders are correct.")
    case_base_loaded = False

st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# UPLOAD & CLASSIFY
# ─────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="section-header">Audio input</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"],
                                     label_visibility="collapsed")

    if uploaded_file:
        # Save to temp
        os.makedirs(output_folder, exist_ok=True)
        wav_path = os.path.join(output_folder, "temp_classify.wav")
        with open(wav_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.markdown('<div class="section-header" style="margin-top:1.2rem">Playback</div>',
                    unsafe_allow_html=True)
        st.audio(uploaded_file)

        # Load audio
        try:
            y, _ = librosa.load(wav_path, sr=sr)
            duration = len(y) / sr

            st.markdown('<div class="section-header" style="margin-top:1rem">Waveform</div>',
                        unsafe_allow_html=True)
            fig_wave = plot_waveform(y, sr)
            st.pyplot(fig_wave, use_container_width=True)
            plt.close(fig_wave)

            mfcc_raw = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30).T
            new_case  = normalize_mfcc(mfcc_raw)

            # Metadata strip
            st.markdown(f"""
            <div style="display:flex;gap:1.8rem;margin-top:0.6rem">
                <div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                                letter-spacing:0.14em;text-transform:uppercase;
                                color:#6b6456">Duration</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.9rem;
                                color:#c5bfb0">{duration:.2f}s</div>
                </div>
                <div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                                letter-spacing:0.14em;text-transform:uppercase;
                                color:#6b6456">Sample rate</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.9rem;
                                color:#c5bfb0">{sr} Hz</div>
                </div>
                <div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                                letter-spacing:0.14em;text-transform:uppercase;
                                color:#6b6456">MFCC frames</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.9rem;
                                color:#c5bfb0">{mfcc_raw.shape[0]}</div>
                </div>
            </div>""", unsafe_allow_html=True)

            with st.expander("MFCC heatmap"):
                fig_mfcc = plot_mfcc_heatmap(mfcc_raw)
                st.pyplot(fig_mfcc, use_container_width=True)
                plt.close(fig_mfcc)

            audio_ok = True

        except Exception as e:
            st.error(f"Audio loading failed: {e}")
            audio_ok = False
    else:
        st.markdown("""
        <div style="background:#0f0f0f;border:1px dashed #2a2a2a;border-radius:8px;
                    padding:3rem 2rem;text-align:center;margin-top:0.5rem">
            <div style="font-size:2rem;margin-bottom:0.6rem">🎵</div>
            <div style="font-family:'DM Mono',monospace;font-size:0.72rem;
                        letter-spacing:0.14em;text-transform:uppercase;color:#3a3530">
                Drop a WAV file above to begin
            </div>
        </div>""", unsafe_allow_html=True)
        audio_ok = False


# ─────────────────────────────────────────────
# RESULTS COLUMN
# ─────────────────────────────────────────────
with col_result:
    st.markdown('<div class="section-header">Classification result</div>', unsafe_allow_html=True)

    if uploaded_file and audio_ok and case_base_loaded:

        classify_btn = st.button("▶ Run Classifier", type="primary")

        if classify_btn:
            with st.spinner("Retrieving similar cases…"):
                try:
                    results, label = retrieve(
                        new_case, template_df, template_details_df, N_compare=N_compare
                    )
                    # Re-apply custom threshold
                    if results[0]["score"] < threshold:
                        label = "unknown"

                    st.session_state["results"] = results
                    st.session_state["label"]   = label
                    st.session_state["new_case"] = new_case
                    st.session_state["filename"] = os.path.splitext(uploaded_file.name)[0]

                except Exception as e:
                    st.error(f"Classification error: {e}")

        # ── Show stored result ──
        if "results" in st.session_state:
            results = st.session_state["results"]
            label   = st.session_state["label"]
            icon    = INSTRUMENT_ICONS.get(label, '❓')
            is_found = label != "unknown"

            st.markdown(f"""
            <div class="result-card">
                <div style="font-family:'DM Mono',monospace;font-size:0.62rem;
                            letter-spacing:0.16em;text-transform:uppercase;
                            color:#6b6456;margin-bottom:0.4rem">Predicted class</div>
                <div class="result-label">{icon} {label.capitalize()}</div>
                <div class="{'result-badge-found' if is_found else 'result-badge-unknown'}">
                    {'✓ matched' if is_found else '✗ below threshold'}
                </div>
                <div style="margin-top:1rem;font-family:'DM Mono',monospace;font-size:0.7rem;
                            color:#6b6456">
                    Top score: {results[0]['score']*100:.1f}% &nbsp;·&nbsp;
                    Threshold: {threshold*100:.0f}%
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown('<div class="section-header">Similarity scores</div>',
                        unsafe_allow_html=True)
            st.markdown(score_bar_html(results), unsafe_allow_html=True)

            # ── Retain ──────────────────────────────────────
            st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)
            st.markdown('<div class="section-header">Retain to case base</div>',
                        unsafe_allow_html=True)

            with st.container():
                st.markdown("""
                <div style="font-family:'DM Sans',sans-serif;font-size:0.82rem;
                            color:#6b6456;margin-bottom:0.8rem">
                    Save this audio as a new case. Select the correct instrument
                    label and provide a unique file ID.
                </div>""", unsafe_allow_html=True)

                rcol1, rcol2 = st.columns([1, 1])
                with rcol1:
                    retain_label = st.selectbox(
                        "Instrument label",
                        options=include_terms,
                        index=include_terms.index(label) if label in include_terms else 0,
                        key="retain_label"
                    )
                with rcol2:
                    retain_id = st.text_input(
                        "File ID (unique)",
                        value=st.session_state.get("filename", "new-001"),
                        key="retain_id",
                        placeholder="e.g. 001-060-100"
                    )

                if st.button("💾 Save Case", key="save_btn"):
                    if not retain_id.strip():
                        st.warning("Please enter a unique file ID.")
                    else:
                        try:
                            dst, saved = retain_case(
                                st.session_state["new_case"],
                                retain_label,
                                retain_id.strip(),
                                template_details_df
                            )
                            if saved:
                                st.success(f"Saved → {os.path.basename(dst)}")
                            else:
                                st.info("A case with that ID already exists — skipped.")
                        except Exception as e:
                            st.error(f"Retain failed: {e}")

    elif not case_base_loaded:
        st.markdown("""
        <div style="background:#150d0d;border:1px solid #3a1a1a;border-radius:8px;
                    padding:2rem;text-align:center;color:#a06060;
                    font-family:'DM Mono',monospace;font-size:0.78rem;
                    letter-spacing:0.08em">
            ⚠ Case base not loaded.<br>Check paths in the sidebar.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#0f0f0f;border:1px dashed #2a2a2a;border-radius:8px;
                    padding:3rem 2rem;text-align:center">
            <div style="font-family:'DM Mono',monospace;font-size:0.72rem;
                        letter-spacing:0.14em;text-transform:uppercase;color:#3a3530">
                Upload a WAV file to classify
            </div>
        </div>""", unsafe_allow_html=True)