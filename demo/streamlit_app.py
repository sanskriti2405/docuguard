"""
DocuGuard live demo (Streamlit).

    pip install -r demo/requirements.txt
    streamlit run demo/streamlit_app.py

Deploy for free on Streamlit Community Cloud: pick this repo, branch `main`,
main file path `demo/streamlit_app.py`.
"""
import base64
import io
import os
import sys

import numpy as np
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docuguard.analyzer import DocuGuard  # noqa: E402

EXAMPLES_DIR = os.path.join(ROOT, "demo", "examples")
EXAMPLES = {
    "Marksheet (forged)": "marksheet_forged.jpg",
    "Invoice (forged)": "invoice_forged.jpg",
    "Invoice (genuine)": "invoice_genuine.jpg",
    "Certificate (forged)": "certificate_forged.jpg",
    "Application form (forged)": "application_forged.jpg",
}
VERDICT_STYLE = {"TAMPERED": ("🔴", "error"), "NEEDS REVIEW": ("🟠", "warning"), "GENUINE": ("🟢", "success")}

st.set_page_config(page_title="DocuGuard: document forgery detection", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    return DocuGuard(os.path.join(ROOT, "models"), threads=2)


def b64_to_img(s):
    return Image.open(io.BytesIO(base64.b64decode(s)))


st.title("🔎 DocuGuard")
st.markdown(
    "**Explainable detection of invisible forgeries in scanned documents.** "
    "Upload a scanned marksheet, certificate, invoice, ID card or form. DocuGuard checks the scanner noise, "
    "JPEG compression history and the printed numbers, then explains in plain English what was changed and how."
)
st.caption(
    "87% accuracy · 0.93 ROC-AUC on 300 held-out documents with template designs never seen in training · "
    "[GitHub](https://github.com/sanskriti2405/docuguard)"
)

left, right = st.columns([1, 2])
with left:
    source = st.radio("Document", ["Try an example", "Upload my own"], horizontal=True)
    rgb = None
    if source == "Try an example":
        choice = st.selectbox("Example", list(EXAMPLES))
        rgb = np.array(Image.open(os.path.join(EXAMPLES_DIR, EXAMPLES[choice])).convert("RGB"))
        st.caption("Examples are synthetic documents from templates the model never saw during training. "
                   "Can you spot the edit before you run it?")
    else:
        up = st.file_uploader("Scanned document (JPG or PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            rgb = np.array(Image.open(up).convert("RGB"))
        st.caption("Upload the original file. Images forwarded through messaging apps are re-compressed, "
                   "which wipes out most of the invisible traces.")
    if rgb is not None:
        st.image(rgb, caption="Input", width="stretch")
    run = st.button("Analyse document", type="primary", disabled=rgb is None, width="stretch")

with right:
    if run and rgb is not None:
        with st.spinner("Analysing scanner noise, compression and text…"):
            report = load_model().analyze(rgb)

        icon, kind = VERDICT_STYLE[report["verdict"]]
        getattr(st, kind)(f"{icon} **{report['verdict']}**, tamper probability {report['tamper_probability']}%")
        st.markdown(report["summary"])
        if report.get("note"):
            st.info(report["note"])

        imgs = report["images"]
        tabs = st.tabs(["Findings", "Heatmap", "Noise", "Compression", "Paper grain"])
        with tabs[0]:
            st.image(b64_to_img(imgs["annotated"]), width="stretch",
                     caption="Red boxes: edited areas. Orange: where copied pixels came from.")
        with tabs[1]:
            st.image(b64_to_img(imgs["heatmap"]), width="stretch",
                     caption="Pixel-level tampering heatmap from the ForensicUNet")
        with tabs[2]:
            st.image(b64_to_img(imgs["noise"]), width="stretch",
                     caption="Local scanner-noise level compared with the page (bright = different)")
        with tabs[3]:
            st.image(b64_to_img(imgs["compression"]), width="stretch",
                     caption="JPEG re-compression response (bright = different history)")
        with tabs[4]:
            st.image(b64_to_img(imgs["grain"]), width="stretch", caption="Amplified paper grain")

        if report["findings"]:
            st.subheader("What was changed")
            for f in report["findings"]:
                with st.expander(f"#{f['id']} {f['title']} ({f['technique_name']}, {f['confidence']}% confidence)",
                                 expanded=True):
                    st.markdown(f"**What:** {f['what']}")
                    st.markdown(f"**How it was done:** {f['how']}")
                    for e in f["evidence"] if isinstance(f["evidence"], list) else [f["evidence"]]:
                        st.markdown(f"- {e}")
                    st.markdown(f"*Why you can't see it:* {f['why_invisible']}")

        st.subheader("Checks")
        for c in report["checks"]:
            st.markdown(f"{'✅' if c['status'] == 'pass' else '❌'} {c['message']}")

        doc = report["document"]
        if doc and (doc["fields"] or doc["table"]):
            with st.expander(f"Text read from the document ({doc['type'] or 'unknown type'})"):
                for fld in doc["fields"]:
                    st.markdown(f"**{fld['label']}:** {fld['value']}")
                if doc["table"]:
                    st.dataframe([dict(Row=r["label"], **r["cells"]) for r in doc["table"]["rows"]],
                                 width="stretch")
        st.caption(f"Analysed in {report['seconds']} s on CPU.")
    else:
        st.markdown("#### How it works")
        st.markdown(
            "1. **Forensics:** measures scanner noise and JPEG-ghost channels across the page\n"
            "2. **Deep learning:** a 0.8M-parameter U-Net (ONNX) produces a tampering heatmap\n"
            "3. **OCR:** reads every field, table and total\n"
            "4. **Machine learning:** gradient boosting scores each field; a random forest names the technique\n"
            "5. **Rules:** arithmetic checks (qty × price = amount, marks → total)\n"
            "6. **Explanation:** every finding is written in plain English with the measured numbers"
        )
        st.markdown("Pick an example on the left and press **Analyse document**.")
