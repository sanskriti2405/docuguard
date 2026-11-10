"""
DocuGuard website: upload a scanned document, get the forensic report.

    pip install -r requirements-web.txt
    python app.py                      # then open http://localhost:5000

Routes
  GET  /              the web app (web/templates/index.html + web/static/)
  POST /api/analyze   multipart form with one image in "file"  ->  the analyzer's JSON report
  GET  /api/health    {"ok": true, "version": ...}
"""
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from docuguard.analyzer import VERSION, DocuGuard

ROOT = os.path.dirname(os.path.abspath(__file__))
MAX_MB = 20
SAMPLES = [  # synthetic documents made with docuguard/generator.py from held-out (test) templates
    dict(file="marksheet.jpg", label="Marksheet"),
    dict(file="certificate.jpg", label="Certificate"),
    dict(file="invoice.jpg", label="Invoice"),
    dict(file="application.jpg", label="Application form"),
]

app = Flask(__name__, static_folder=os.path.join(ROOT, "web", "static"),
            template_folder=os.path.join(ROOT, "web", "templates"))
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

_analyzer = None


def analyzer():
    """Load the models once, on the first request."""
    global _analyzer
    if _analyzer is None:
        _analyzer = DocuGuard(os.path.join(ROOT, "models"))
    return _analyzer


@app.get("/")
def index():
    return render_template("index.html", samples=SAMPLES, max_mb=MAX_MB, version=VERSION)


@app.get("/api/health")
def health():
    return jsonify(ok=True, version=VERSION)


@app.post("/api/analyze")
def analyze():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify(error="Choose an image of a scanned document to analyse."), 400
    bgr = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="DocuGuard can't read that file. Upload a JPG or PNG image of the scanned page."), 400
    dg = analyzer()
    try:
        report = dg.analyze(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except Exception as e:  # keep the message short for the page; the traceback goes to the server log
        app.logger.exception("analysis failed")
        return jsonify(error=f"The analysis stopped unexpectedly ({type(e).__name__}). Try another image."), 500
    thr = dg.cfg.get("page_threshold", 0.5)
    report["thresholds"] = dict(review=round((thr - 0.15) * 100, 1), tampered=round(thr * 100, 1))
    report["filename"] = os.path.basename(upload.filename)
    return jsonify(report)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"That file is larger than {MAX_MB} MB. Upload the scanned page on its own."), 413


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
