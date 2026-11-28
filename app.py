"""
app.py — Tomato Disease Detection + RAG Treatment Advisor
=========================================================

"""

import os
import sys
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path


# python-dotenv reads .env in the project root and injects into os.environ
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path, override=False)
    else:
        # Try current working directory as fallback
        load_dotenv(override=False)
except ImportError:
    pass   # dotenv not installed — rely on env vars set externally

# ── Validate critical env vars early ─────────────────────────────
_MODEL_PATH        = os.getenv("MODEL_PATH", "tomato_best_model.pth").strip()
_VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "tomato_rag_db").strip()

# ── Page config (must be first) ──────────────────────────────────
st.set_page_config(
    page_title="TomatoDoc — Disease Detector & Advisor",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; background:#0f0f0f; color:#f0f0f0; }
.main { background:#0f0f0f; }
.result-banner { border-radius:14px; padding:22px 28px; margin-bottom:20px; border-left:5px solid; }
.stButton > button {
    background:linear-gradient(135deg,#dc2626,#ef4444) !important;
    color:white !important; border:none !important; border-radius:10px !important;
    font-weight:600 !important; padding:0.65rem 2rem !important;
}
.stButton > button:hover { background:linear-gradient(135deg,#ef4444,#f87171) !important; }
section[data-testid="stSidebar"] { background:#111 !important; border-right:1px solid #222; }
[data-testid="stFileUploader"] {
    background:rgba(239,68,68,0.04); border:2px dashed rgba(239,68,68,0.25) !important; border-radius:12px;
}
.stTabs [data-baseweb="tab-list"] { background:#1a1a1a; border-radius:10px; gap:4px; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#888; border-radius:8px; }
.stTabs [aria-selected="true"] { background:#2a2a2a !important; color:#f0f0f0 !important; }
[data-testid="metric-container"] { background:#1a1a1a; border:1px solid #2a2a2a; border-radius:10px; padding:12px; }
hr { border-color:#2a2a2a !important; }
.rag-response { background:#111; border:1px solid #2a2a2a; border-radius:12px; padding:24px; line-height:1.75; font-size:14px; }
</style>
""", unsafe_allow_html=True)


# ── Cached loaders (keyed on path/key so cache invalidates on change) ──
@st.cache_resource(show_spinner="Loading CNN model...")
def load_cnn(model_path: str):
    from cnn_inference import load_model
    return load_model(model_path)


@st.cache_resource(show_spinner="Starting Ollama RAG pipeline...")
def load_rag(vector_store_path: str):
    from rag_pipeline import TomatoRAGPipeline
    return TomatoRAGPipeline(vector_store_path=vector_store_path)


# ── Confidence chart ──────────────────────────────────────────────
def confidence_chart(top5, pred_label):
    labels = [t[0] for t in top5]
    probs  = [t[1] * 100 for t in top5]
    colors = [
        "rgba(239,68,68,0.9)" if l == pred_label
        else "rgba(255,255,255,0.12)"
        for l in labels
    ]
    fig = go.Figure(go.Bar(
        x=probs, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{p:.1f}%" for p in probs],
        textposition="outside",
        textfont=dict(color="#e0e0e0", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0", family="Inter"),
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, 120]),
        yaxis=dict(tickfont=dict(size=12), autorange="reversed"),
        margin=dict(l=10, r=60, t=10, b=10), height=230, showlegend=False,
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    # Model path — read from .env, allow override in sidebar
    model_path = st.text_input(
        "Model path (.pth)",
        value=_MODEL_PATH,
        help="Set MODEL_PATH in .env or override here",
    )

    st.divider()
    st.markdown("### 🧠 System Status")
    model_exists = Path(model_path).exists()
    rag_exists   = Path(_VECTOR_STORE_PATH).exists()

    # Check Ollama live
    import requests as _req
    try:
        _r = _req.get("http://localhost:11434/api/tags", timeout=2)
        ollama_running = _r.status_code == 200
        _models = [m["name"] for m in _r.json().get("models", [])]
        model_pulled = any("mistral" in m for m in _models)
    except Exception:
        ollama_running = False
        model_pulled   = False

    st.markdown(
        f"CNN Model   : {'✅ Found' if model_exists else '❌ Not found'}  \n"
        f"RAG DB      : {'✅ Ready' if rag_exists else '❌ Run build_knowledge_base.py'}  \n"
        f"Ollama      : {'✅ Running' if ollama_running else '❌ Not running — start Ollama'}  \n"
        f"phi3:mini  : {'✅ Pulled' if model_pulled else '❌ Run: ollama pull phi3:mini'}"
    )

    if not ollama_running:
        st.warning("Ollama is not running.\nDownload: https://ollama.com/download", icon="🦙")
    elif not model_pulled:
        st.warning("Run in terminal:\n`ollama pull phi3:mini`", icon="⬇️")

    st.divider()
    st.markdown("### 🍅 Detectable Diseases")
    for d in ["Bacterial Spot","Early Blight","Late Blight","Leaf Mold",
              "Septoria Leaf Spot","Spider Mites","Target Spot",
              "Yellow Leaf Curl Virus","Tomato Mosaic Virus","Healthy ✅"]:
        st.markdown(f"• {d}")

    st.divider()
    st.caption("CNN: EfficientNetV2-S | Accuracy: 98.33%")
    st.caption("RAG: LangChain + phi3:mini + FAISS")


# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:28px 0 20px 0">
  <h1 style="margin:0;font-size:2.2rem;font-weight:700;">🍅 TomatoDoc</h1>
  <p style="margin:4px 0 0 0;color:#888;font-size:15px;">
    CNN detects tomato leaf disease → RAG generates expert treatment advice
  </p>
</div>
""", unsafe_allow_html=True)
st.divider()

# ── Main layout ───────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    st.markdown("### 📸 Upload Leaf Image")
    st.caption("JPG · PNG · WEBP — clear photo of a single leaf")

    uploaded = st.file_uploader("", type=["jpg","jpeg","png","webp"],
                                label_visibility="collapsed")

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        st.image(pil_img, use_container_width=True, caption=uploaded.name)
        st.divider()

        ready = model_exists and rag_exists and ollama_running and model_pulled
        if not model_exists:
            st.error(f"Model not found: `{model_path}`  \nCheck MODEL_PATH in `.env`")
        if not rag_exists:
            st.error("RAG DB missing. Run: `python build_knowledge_base.py`")
        if not ollama_running:
            st.error("Ollama is not running. Start the Ollama app.")
        if ollama_running and not model_pulled:
            st.error("Run in terminal: `ollama pull phi3:mini`")

        analyze_btn = st.button("🔬 Detect & Get Advice",
                                use_container_width=True, disabled=not ready)
    else:
        st.markdown("""
        <div style="border:2px dashed rgba(239,68,68,0.2);border-radius:14px;
                    min-height:280px;display:flex;align-items:center;
                    justify-content:center;flex-direction:column;gap:12px;">
          <span style="font-size:52px;opacity:0.25;">🍃</span>
          <p style="color:#555;margin:0;font-size:14px;">Drop a leaf image here</p>
        </div>""", unsafe_allow_html=True)
        analyze_btn = False

    with st.expander("ℹ️ How it works"):
        st.markdown("""
1. **CNN** — EfficientNetV2-S classifies the disease from the image
2. **Retrieval** — Top-5 chunks fetched from FAISS  
   *(built from UMN Extension + UC IPM + expert docs)*
3. **Generation** — Gemini 1.5 Flash generates structured advice  
   grounded in the retrieved evidence — no hallucination
        """)

with col_right:
    st.markdown("### 📊 Results")

    if not uploaded:
        st.markdown("""
        <div style="border:1px solid #2a2a2a;border-radius:14px;
                    min-height:280px;display:flex;align-items:center;
                    justify-content:center;flex-direction:column;gap:10px;">
          <span style="font-size:44px;opacity:0.15;">🔬</span>
          <p style="color:#444;margin:0;font-size:13px;">Results appear here</p>
        </div>""", unsafe_allow_html=True)

    elif not analyze_btn:
        st.info("Click **Detect & Get Advice** to run the full pipeline.", icon="👈")

    else:
        # ── Step 1: CNN inference ─────────────────────────────────
        with st.spinner("Running CNN inference..."):
            cnn_model  = load_cnn(model_path)
            from cnn_inference import predict
            cnn_result = predict(cnn_model, pil_img)

        label      = cnn_result["label"]
        confidence = cnn_result["confidence"]
        severity   = cnn_result["severity"]
        sev_color  = cnn_result["sev_color"]
        top5       = cnn_result["top5"]
        is_healthy = (label == "Healthy")

        # ── Disease banner ────────────────────────────────────────
        icon = "✅" if is_healthy else "⚠️"
        st.markdown(f"""
        <div class="result-banner" style="background:rgba(255,255,255,0.03);
             border-left-color:{sev_color};">
          <div style="display:flex;align-items:center;gap:16px;">
            <span style="font-size:38px;">{icon}</span>
            <div style="flex:1;">
              <div style="color:{sev_color};font-size:22px;font-weight:700;">{label}</div>
              <div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap;">
                <span style="background:rgba(255,255,255,0.08);color:{sev_color};
                       padding:3px 12px;border-radius:20px;font-size:12px;font-weight:600;">
                  {confidence*100:.1f}% confidence
                </span>
                <span style="background:rgba(255,255,255,0.08);color:{sev_color};
                       padding:3px 12px;border-radius:20px;font-size:12px;font-weight:600;">
                  Severity: {severity}
                </span>
              </div>
            </div>
            <div style="font-size:34px;font-weight:700;color:{sev_color};">
              {confidence*100:.0f}%
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Top-5 bar chart ───────────────────────────────────────
        st.plotly_chart(confidence_chart(top5, label), use_container_width=True)
        st.divider()

        # ── Step 2: RAG ───────────────────────────────────────────
        if is_healthy:
            st.success(
                "🌱 Your tomato plant looks healthy!\n\n"
                "Continue regular monitoring, consistent watering, "
                "and annual crop rotation to stay disease-free.",
                icon="✅"
            )
        else:
            rag_tab, src_tab = st.tabs(["💊 Treatment Advice", "📚 Sources"])

            with rag_tab:
                with st.spinner("Querying phi3:mini locally via Ollama..."):
                    rag        = load_rag(_VECTOR_STORE_PATH)
                    rag_result = rag.query(label, confidence)

                st.markdown(
                    f'<div class="rag-response">{rag_result["answer"]}</div>',
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="⬇️ Download advice (.txt)",
                    data=rag_result["answer"],
                    file_name=f"{label.replace(' ','_')}_advice.txt",
                    mime="text/plain",
                )

            with src_tab:
                if rag_result["sources"]:
                    st.markdown("**Retrieved from:**")
                    for s in rag_result["sources"]:
                        url = s.get("url", "")
                        src = s.get("source", "")
                        if url and url != "internal":
                            st.markdown(f"- [{src}]({url})")
                        else:
                            st.markdown(f"- {src} *(internal knowledge base)*")
                else:
                    st.info("No source metadata available.")

# ── Footer ────────────────────────────────────────────────────────
st.divider()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("CNN",       "EfficientNetV2-S")
c2.metric("Accuracy",  "98.33%")
c3.metric("Classes",   "10")
c4.metric("LLM",       "phi3:mini (local)")
c5.metric("Vector DB", "FAISS")
st.markdown(
    "<p style='text-align:center;color:#333;font-size:12px;margin-top:16px;'>"
    "TomatoDoc · EfficientNetV2-S + LangChain RAG + phi3:mini · PlantVillage Dataset"
    "</p>",
    unsafe_allow_html=True,
)