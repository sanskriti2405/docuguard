<h1 align="center">🔎 DocuGuard</h1>
<p align="center"><b>Explainable detection of invisible forgeries in scanned documents</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/ONNX%20Runtime-inference-005CED?logo=onnx&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-forensics-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" />
</p>

<p align="center">
  <b>87% accuracy</b> · <b>0.93 ROC-AUC</b> · <b>0.79 pixel F1</b> · <b>~2 s per page on CPU</b><br/>
  <sub>held-out test set: 300 documents built from template designs never seen in training</sub>
</p>

<p align="center">
  <a href="https://docuguard-sanskriti.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live demo"/></a><br/>
  <b><a href="https://docuguard-sanskriti.streamlit.app">▶ Try the live demo</a></b>: pick an example or upload a scanned document
</p>

---

A forged marksheet or invoice rarely *looks* forged. A careful forger uses the same font, size, colour and position, so the change is too small for the eye to notice.

But the edit does **not** carry the scan's fingerprint: the sensor noise, paper grain and JPEG compression history are different. DocuGuard measures those invisible traces, combines them with OCR and arithmetic checks, and returns a verdict **with a plain-English explanation of every finding**.

### Can you spot them?

Each pair is the genuine scan on the left and the forgery on the right, zoomed in 4×:

<p align="center"><img src="results/invisible_forgeries_4x.jpg" width="760" alt="Genuine vs forged crops at 4x zoom"/></p>

Measured over 150 test forgeries (`results/invisibility.json`):

- A forgery differs from the same document *honestly printed* with the new value by a median of **5.6 brightness levels out of 255**.
- Two honest scans of that same page already differ by **4.0 levels**, so a forgery is only **1.4×** further away than ordinary scanner noise.
- The median local contrast of the edited patch is **2.1%**, around the human just-noticeable difference.

### What a report looks like

> *Illustrative example of the report format:*
>
> **The MARKS of 'Machine Learning' was changed**: *Cover-and-retype, 91% confidence*
> - Scanner noise here is 47% weaker than on the rest of the page. The area is "too clean" to have been scanned together with the page.
> - It reacts 1.8× more strongly to JPEG re-compression than the rest of the page. It was edited and saved after the page was scanned.
> - Arithmetic check: the subject marks add up to 371, but the printed Total is 395.
>
> *Why you can't see it:* same font, size, colour and position as the real printing. The only difference is the scanner grain.

Every sentence comes from a template in [`explain.py`](docuguard/explain.py) and is filled in with a number measured on the page.

---

## ✨ Highlights

- **Five forgery techniques:** cover-and-retype, copy-move, splice from another document, erasure, text insertion
- **Five document types:** marksheet, certificate, invoice, ID card, application form
- **Hybrid pipeline:** classical CV forensics + a small U-Net + gradient boosting / random forest + business rules
- **Explainable by design:** findings name the field ("the MARKS in the 'Statistics' row"), the technique, the evidence, and why it is invisible
- **Lightweight:** a 0.8M-parameter U-Net (3 MB ONNX) runs on CPU. The ML models are stored as plain JSON, so serving needs only NumPy (no scikit-learn).
- **Honest evaluation:** the test set uses unseen template designs, thresholds are chosen on validation only, and there is a separate robustness study on re-compressed images

---

## 📊 Results

### Held-out test set (300 documents: 150 genuine, 150 forged)

| Metric | Score |
|---|---|
| Document accuracy | **87.0%** |
| ROC-AUC | **0.927** |
| Precision / Recall / F1 | 0.878 / 0.860 / 0.869 |
| False alarms on genuine documents | 12.0% |
| Pixel F1 (localisation of the edit) | **0.794** |
| A finding lands on the real edit | 80.0% |
| Correct field named in the explanation | 83.8% |
| Changed value read correctly by OCR | 88.8% |
| Technique named correctly | 72.4% |
| Arithmetic checks catch inconsistent forgeries | 88.9% |
| Arithmetic false alarms on genuine documents | 0.7% |
| Time per document (CPU) | 2.1 s |

<p align="center">
  <img src="results/test_confusion_matrix.png" width="360" alt="Confusion matrix, test set"/>
</p>

### Detection rate by forgery technique

<p align="center"><img src="results/detection_by_technique.png" width="680" alt="Detection rate by technique"/></p>

| Document type | Accuracy |
|---|---|
| ID card | 90.0% |
| Application form | 88.3% |
| Invoice | 88.3% |
| Marksheet | 86.7% |
| Certificate | 81.7% |

### Training

ForensicUNet was trained in three stages: 24 epochs on full pages, then 10 epochs with extra paired crops (each forged area shown next to the same spot on its genuine twin), then 10 epochs with mined hard examples.

<p align="center"><img src="results/training_curves.png" width="720" alt="ForensicUNet training curves"/></p>

The final validation scores were a page AUC of **0.880** and an accuracy of **82.0%**. Both are in `models/config.json`, and validation is the only split used to pick thresholds.

### Robustness study: heavy re-compression

Every test image was re-saved at JPEG quality 60–80 before analysis, which imitates forwarding through a messaging app:

| | Clean test set | Re-compressed |
|---|---|---|
| Accuracy | 87.0% | 53.3% |
| ROC-AUC | 0.927 | 0.572 |
| Pixel F1 | 0.794 | 0.286 |
| Erasure detected | 95.2% | 76.2% |
| Arithmetic checks catch inconsistent forgeries | 88.9% | 92.6% |

<p align="center"><img src="results/test_laundered_confusion_matrix.png" width="360" alt="Confusion matrix, re-compressed test set"/></p>

Heavy re-compression wipes out most of the noise and JPEG evidence, and the pixel-level detector falls close to chance. The **OCR arithmetic checks are not affected** because they read the numbers, not the pixels. Training on re-compressed copies is the main next step.

---

## 🧭 How it works

```mermaid
flowchart LR
    A[Scanned page] --> B[Forensic channels<br/>noise residuals + JPEG ghosts]
    B --> C[ForensicUNet<br/>tampering heatmap]
    A --> D[OCR<br/>fields + tables]
    C --> E[Candidates<br/>heatmap areas + every text box]
    D --> E
    E --> F[Gradient boosting<br/>was this field edited?]
    F --> G[Random forest<br/>which technique?]
    D --> H[Rules<br/>totals, percentages, dates]
    F --> I[Logistic regression<br/>final verdict]
    H --> I
    G --> J[Plain-English report]
    I --> J
```

| Stage | What it does | File |
|---|---|---|
| 1. CV forensics | 7 channels: grayscale, 3 noise residuals, 3 JPEG ghosts, all normalised to the page itself | [`forensics.py`](docuguard/forensics.py) |
| 2. Deep learning | ForensicUNet at **full resolution** (resizing would erase the traces) produces a per-pixel heatmap | [`model.py`](docuguard/model.py) |
| 3. OCR | RapidOCR reads key–value fields and tables, and short numbers are re-read from 3× zoomed crops | [`ocr.py`](docuguard/ocr.py) |
| 4. Candidates | 40+ measurements per area, z-scored against the other fields of the same page | [`candidates.py`](docuguard/candidates.py), [`regions.py`](docuguard/regions.py) |
| 5. ML | Gradient boosting scores each candidate, and a random forest names the technique | [`train_ml.py`](docuguard/train_ml.py), [`forest.py`](docuguard/forest.py) |
| 6. Rules | Checks qty × price = amount, marks → total → percentage → result, and valid dates | [`rules.py`](docuguard/rules.py) |
| 7. Verdict | Logistic regression on the page summary, with the threshold chosen on validation only | [`analyzer.py`](docuguard/analyzer.py) |
| 8. Explanation | Says what changed, how, the evidence, and why it is invisible, for each finding | [`explain.py`](docuguard/explain.py) |

### Forensic signals

| Signal | What it catches |
|---|---|
| **Noise ratio** | Retyped or painted areas are "too clean", or too noisy if spliced from another scan |
| **Noise correlation** | Real sensor noise is slightly correlated (demosaicing), while noise added by an editor is not |
| **Paper texture** | Repainted paper loses its fibre texture |
| **JPEG ghosts** | Edited areas have a different compression history from the rest of the page |
| **Copy-move search** | A pasted character carries the *same* noise grains as its source, not just the same shape |
| **Edge sharpness / colour shift** | Typed text is sharper or softer, and patched paper is a slightly different colour |

---

## 🧪 Synthetic dataset

Real forged documents with pixel-level ground truth aren't publicly available, so [`generator.py`](docuguard/generator.py) builds them:

1. **Render** a document from one of 40 template designs.
2. **Simulate a scanner:** lens blur, paper texture, uneven light, correlated sensor noise, and a first JPEG save (Q1).
3. **Forge it like a careful human:** eyedropper ink colour, matched blur, and clone-stamp or inpaint fills. Half the time a "smart" forger also updates the totals so the arithmetic still works.
4. **Save again (Q2).** Genuine twins are saved the same way, so "saved twice" proves nothing on its own.

The dataset has 1,000 genuine/forged pairs (2,000 images), split **by template**: train uses templates 0–27, validation 28–33 and test 34–39.

---

## 🚀 Run it on your laptop (VS Code)

These steps were tested from a fresh clone on Python 3.11 and 3.13. They take about 5 minutes, and you do **not** need a GPU or PyTorch: the trained models are already in `models/` and run on the CPU.

### 1. Prerequisites

| You need | Why | Get it |
|---|---|---|
| **Python 3.10 – 3.13** (64-bit) | runs DocuGuard | [python.org/downloads](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** in the installer. |
| **Git** | to clone the repo | [git-scm.com](https://git-scm.com/downloads) |
| **VS Code** + the **Python** extension (Microsoft) | editor, terminal and Run button | [code.visualstudio.com](https://code.visualstudio.com/), then Extensions (`Ctrl+Shift+X`) → search "Python" |
| ~1 GB free disk | Python packages | |

Check Python in a terminal: `python --version` (Windows) or `python3 --version` (macOS / Linux).

### 2. Get the code and open it in VS Code

```bash
git clone https://github.com/sanskriti2405/docuguard.git
cd docuguard
code .
```

If `code .` isn't found, open VS Code and use **File → Open Folder…** to open the `docuguard` folder. Every command below is run in VS Code's terminal (**Terminal → New Terminal**, or `` Ctrl+` ``), from the `docuguard` folder.

### 3. Create a virtual environment

A virtual environment keeps DocuGuard's packages separate from the rest of your laptop.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Then tell VS Code to use it: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one marked `.venv`. New terminals will activate it automatically.

### 4. Install the packages

```bash
python -m pip install --upgrade pip
pip install -r requirements-web.txt     # web app + everything needed to analyse documents (no PyTorch)
pip install pandas matplotlib           # only to generate sample documents in step 6
```

Only install `requirements-train.txt` if you want to retrain the models (it adds PyTorch, ~1–2 GB).

### 5. Start the web app

```bash
python app.py
```

Open **http://localhost:5000** in your browser. Drop a scan (or pick one of the four built-in samples) and the page shows the verdict, the tamper probability, every finding as a numbered box on the page, the forensic layers (heatmap, noise, compression, scanner grain), the checks, and the text DocuGuard read. The report can be downloaded as JSON. Press `Ctrl+C` in the terminal to stop the server.

You can also start it from VS Code: **Run and Debug** (`Ctrl+Shift+D`) → **"DocuGuard: web app"** → ▶.

The same analysis is available as an API: `POST /api/analyze` with the image in a multipart field named `file` returns the report, plus `thresholds` and `filename`. `GET /api/health` checks the server is up. The frontend is plain HTML, CSS and JavaScript in `web/` (no build step).

Steps 6–8 are optional: they run DocuGuard without the browser.

### 6. Make some sample documents

The repo has no real documents in it, so generate a few synthetic ones (genuine + forged pairs):

```bash
python -m docuguard.generator samples 4 42
```

This writes 8 images to `samples/train/images/` and `samples/test/images/`. `samples/metadata.csv` says which ones are forged and how, so you can check DocuGuard's answers.

### 7. Run it from the command line

**From the terminal**
```bash
python analyze.py samples/test/images --save-images out
```

You should see something like:

```
=== samples/test/images/doc_0003_b.jpg
Verdict: TAMPERED  (tamper probability 88.6%, 1.02 s)
...
- 'Grade' was changed: The original value was painted over with paper colour and new text was typed on top ...
```

The annotated page, heatmap, noise map and compression map for each document are saved in `out/`. Open them in VS Code to see where the edit is.

**From VS Code's Run button:** open the **Run and Debug** panel (`Ctrl+Shift+D`), choose **"DocuGuard: analyse sample documents"** (or **"…a file I pick"** to type any image path), and press ▶ (`F5`). These are defined in `.vscode/launch.json`.

**On your own documents:** `python analyze.py path/to/scan.jpg` (JPG or PNG; a folder works too). Use the original file: screenshots, phone photos of screens and images forwarded through chat apps lose most of the evidence (see Limitations).

Other options: `--json report.json` saves the full report, and `--no-ocr` skips text reading for a faster, pixels-only check. Run `python analyze.py --help` for the list.

### 8. Use it from Python

```python
from docuguard.analyzer import DocuGuard

dg = DocuGuard("models")
report = dg.analyze_file("samples/test/images/doc_0003_b.jpg")

print(report["verdict"], report["tamper_probability"])
print(report["summary"])
for f in report["findings"]:
    print(f"- {f['title']}: {f['how']}")
    for e in f["evidence"]:
        print("    •", e)
```

`report["images"]` also contains base64 images of the annotated page, the heatmap overlay, the noise map, the compression map and the scanner grain.

### Streamlit demo

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

The same app runs on Streamlit Community Cloud (main file `demo/streamlit_app.py`). It includes five example documents from held-out templates in `demo/examples/`.

### Environment variables

None are required. These optional ones exist:

| Variable | Default | What it does |
|---|---|---|
| `DOCUGUARD_THREADS` | number of CPU cores, at most 4 | CPU threads used by the U-Net. Lower it if your laptop gets slow while analysing. |
| `PORT` | `5000` | Port the web app listens on. |
| `HOST` | `127.0.0.1` | Address the web app listens on. `0.0.0.0` lets other devices on your Wi-Fi (e.g. your phone) open it at `http://<your-laptop-IP>:PORT`. |

Set one for the current terminal with `$env:PORT = "8000"` (PowerShell) or `export PORT=8000` (macOS / Linux), then run `python app.py` again.

### Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` (Windows) | Python isn't on PATH. Re-run the installer, choose **Modify**, and tick **"Add Python to environment variables"**, or use `py` instead of `python`. Then open a new terminal. |
| `python: command not found` (macOS / Linux) | Use `python3`. |
| PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Or use Command Prompt and run `.venv\Scripts\activate.bat`. |
| `ModuleNotFoundError: No module named 'cv2'` (or `onnxruntime`, `PIL` …) | The virtual environment isn't active, or VS Code is using another interpreter. Activate it (step 3), check that the prompt shows `(.venv)`, and pick `.venv` in **Python: Select Interpreter**. |
| `ModuleNotFoundError: No module named 'docuguard'` | Run commands from the repo's top folder (the one with `analyze.py`), not from inside `docuguard/docuguard/`. |
| `Address already in use` / port 5000 is busy | Another program is using it (on macOS, often AirPlay Receiver). Use another port: `PORT=8000 python app.py` (macOS / Linux) or `$env:PORT = "8000"; python app.py` (PowerShell), then open http://localhost:8000. |
| Browser says "can't reach this page" | Check the terminal: the server must still be running (`Running on http://127.0.0.1:5000`). Use `http://`, not `https://`. |
| `Cannot uninstall blinker` during `pip install` | Only happens outside a virtual environment (Linux system Python). Use a venv (step 3), or add `--ignore-installed blinker`. |
| `RuntimeError: DejaVu fonts not found` when generating samples | `pip install matplotlib` (the generator borrows its fonts). |
| `No module named 'pandas'` when generating samples | `pip install pandas`. |
| `onnxruntime` fails to install | Use a 64-bit Python 3.10–3.13. On older Windows machines, also install the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist). |
| `cannot read image …` | Check the path and that the file is a real JPG/PNG. PDFs aren't supported yet: export the page as an image first. |
| `Note: Text reading unavailable (…)` in the output | OCR failed to load, so only the pixel checks ran. Reinstall with `pip install --force-reinstall rapidocr-onnxruntime==1.2.3`. |
| `Note: The image was shrunk …` | The image is larger than 1600 px, which weakens the traces. This is a warning, not an error. |
| Every result says GENUINE on your own photos | Expected for heavily compressed images (phone photos, WhatsApp forwards). DocuGuard is trained on scans; see Limitations. |

### Reproduce everything

```bash
# 1. dataset (1000 pairs, seed 42)
python -m docuguard.generator data 1000 42

# 2. deep-learning stage
python -m docuguard.train data --epochs 24 --out models
cp models/training_log.csv models/training_log_stage1.csv
python -m docuguard.extra_crops extra --pairs 3000
python -m docuguard.train data --init models/forensic_unet.pt --extra extra --epochs 10 --out models
cp models/training_log.csv models/training_log_finetune.csv
python -m docuguard.hard_crops data --model models/forensic_unet.pt --out hard
python -m docuguard.train data --init models/forensic_unet.pt --extra extra --hard hard --epochs 10 --out models
cp models/training_log.csv models/training_log_hard.csv

# 3. ML stages + thresholds (uses train/validation only)
python -m docuguard.train_ml data --models models

# 4. evaluation on held-out templates
python -m docuguard.evaluate data --models models --out results
python -m docuguard.evaluate data --models models --out results --launder
python -m docuguard.invisibility data --out results
python -m docuguard.figures --models models --results results
```

---

## ⚠️ Limitations

- **Synthetic data only.** Real scanners, phone cameras and printers vary more than the simulation does.
- **Re-compression.** Forwarding through messaging apps (JPEG 60–80) removes most pixel evidence, and accuracy drops to 53% (see above).
- **Copy-move is the hardest technique (66% detected).** The source of the copied character is located in only 3% of cases.
- **Technique naming:** retype is sometimes confused with copy-move, insert or splice, because all of them leave a "patched" area.
- **False alarms:** 12% of genuine documents are flagged at the default threshold.
- **Large images** are downscaled to 1600 px, which weakens the traces. Upload the original file when possible.
- **Rule checks** currently cover marksheets and invoices, plus dates on every document type.

---

## 📁 Repository structure

```
docuguard/
├── docuguard/
│   ├── generator.py      synthetic documents + invisible forgeries
│   ├── forensics.py      noise residuals, JPEG ghosts, page compression history
│   ├── model.py          ForensicUNet
│   ├── train.py          U-Net training + ONNX export
│   ├── extra_crops.py    extra paired crops (forged vs genuine twin)
│   ├── hard_crops.py     hard-example mining
│   ├── ocr.py            fields, tables, location context
│   ├── regions.py        per-region measurements + copy-move search
│   ├── candidates.py     page-relative candidate features
│   ├── forest.py         NumPy runtime for GBM / RF / logistic regression
│   ├── train_ml.py       candidate, technique and page models
│   ├── rules.py          arithmetic and date checks
│   ├── explain.py        plain-language explanations
│   ├── analyzer.py       full pipeline
│   ├── evaluate.py       metrics + re-compression study
│   ├── invisibility.py   how invisible are the forgeries?
│   └── figures.py        report figures
├── web/
│   ├── templates/        index.html (the web app page)
│   └── static/           css, js, IBM Plex fonts, sample documents
├── analyze.py            command-line tool: analyse images or folders
├── .vscode/launch.json   VS Code run configurations
├── models/               trained U-Net (.onnx / .pt), ML models (.json), thresholds, training logs
├── results/              metrics (.json), per-document predictions (.csv), figures
├── demo/                 Streamlit live demo + example documents
├── app.py                Flask web app + /api/analyze
├── requirements-web.txt
└── requirements-train.txt
```

---

## 👩‍💻 Author

**Sanskriti Goel**, BSc (Hons) Artificial Intelligence, NMIMS Navi Mumbai · [LinkedIn](https://www.linkedin.com/in/sanskriti-goel5/)
Solo capstone project.
