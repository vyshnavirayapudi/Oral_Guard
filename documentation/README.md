# OralGuard: Fog-Enabled AI for Oral Lesion Screening (Google Colab Version)

> **Medical Disclaimer:** AI-generated preliminary screening result. This is not a medical diagnosis. Clinical examination by a qualified healthcare professional is required.

---

## 1. Project Overview

OralGuard is an end-to-end computer vision and FastAPI screening prototype designed for preliminary oral lesion classification across four classes from the inspected Roboflow dataset (`Benign`, `Normal`, `OPMD`, `OSCC`).

The entire workflow runs cell-by-cell inside **`notebooks/OralGuard_Colab.ipynb`** with permanent persistence to Google Drive (`MyDrive/OralGuard/`).

### Key Findings from Inspecting the Existing Project
- **Existing code/models:** No prior `.ipynb`, Random Forest, SVM, or pretrained model files were initially present in the project root. Accordingly, the notebook builds a clean, reproducible **Random Forest baseline** (and explicitly detects/reports any existing `.ipynb`/`.py`/SVM files if found in Google Drive).
- **Dataset format:** Roboflow Multi-Class Classification (`Final Data - v2 2025-02-11 10:29pm`, CC BY 4.0) using `_classes.csv` inside `train/`, `valid/`, and `test/` rather than class-named subfolders.
- **Total images:** 1,000 `.jpg` images (`train`: 700, `valid`: 200, `test`: 100), all `256×256` RGB, already EXIF-oriented and resized by Roboflow with no augmentation applied.
- **Data quality issues discovered during inspection:**
  - 2 unlabeled (`0,0,0,0`) rows in `test/_classes.csv`: `OPMD-246_jpg.rf.7c89f6e88ab8037db5f0a89d58029a6d.jpg` and `Benign-218_jpg.rf.e40d01a66dea07d30ea0e76312093932.jpg`.
  - 1 filename-prefix vs. CSV-label mismatch in `train/_classes.csv`: `OPMD-120_jpg.rf.a42c5cbeed4490f66494938aae769b18.jpg` (prefix `OPMD`, CSV label `Benign`).
  - 0 exact SHA-256 duplicates, 2 perceptually identical (`dHash = 0`) pairs (including 1 cross-class pair: `OPMD-233` vs `Benign-2`), and 10 very close (`dHash 1–4`) pairs across splits.
  - No patient/subject identifiers exist in the dataset metadata; this limitation is documented explicitly when performing stratified/near-duplicate-grouped splitting.

---

## 2. True Local Fog Computing vs. Google Colab Cloud Demo

| Aspect | Google Colab Demonstration (This Notebook) | True Local Laptop Fog Node (Future Deployment) |
|---|---|---|
| **Internet Requirement** | Required (Colab runtime + Cloudflare Tunnel + clients) | None during screening (local Wi-Fi LAN only) |
| **Compute Location** | Remote Google cloud VM (GPU/CPU) | Local laptop/edge workstation on clinic LAN |
| **Client Access** | Temporary public `trycloudflare.com` HTTPS URL | Static local LAN URL (`http://192.168.x.x:8000`) |
| **Latency** | Higher (WAN upload + tunnel hop + inference) | Low (LAN hop + local inference) |
| **Privacy / Data Residency** | Images traverse cloud tunnel & Colab VM | Images remain strictly on local LAN & laptop |
| **Purpose** | Model development, comparison, Grad-CAM, multi-client demo | Offline fog-assisted clinical prototype |

**Important:** This Google Colab implementation is **NOT** an offline fog node. Never claim offline operation while running on Google Colab.

---

## 3. Directory Structure

```text
MyDrive/OralGuard/
├── dataset/                # Raw dataset (preserved untouched) + clean split CSVs
├── notebooks/              # OralGuard_Colab.ipynb
├── models/
│   ├── random_forest/      # model.joblib, scaler.joblib, feature_config.json, metrics
│   ├── mobilenetv2/        # best_model.keras, history.json, metrics
│   └── selected_model_metadata.json
├── backend/
│   ├── database.py         # Thread-safe SQLite WAL wrapper
│   ├── inference.py        # Shared RF/MobileNetV2 preprocessing & ModelService
│   ├── app.py              # FastAPI server
│   └── static/
│       ├── index.html      # Android Chrome mobile screening UI
│       └── dashboard.html  # Laptop monitoring dashboard
├── database/               # oralguard.db + UUID-named uploaded images
├── results/
│   ├── graphs/             # Class distribution, training curves, confusion matrices, Grad-CAM
│   ├── reports/            # Dataset audit JSON/CSV, classification reports, testing report
│   └── comparisons/        # RF vs MobileNetV2 comparison CSV & charts
├── tests/
│   └── test_oralguard.py   # Automated unit/API/concurrency tests
└── documentation/          # Architecture/workflow diagrams, README, local fog guide
```

---

## 4. Quick Start in Google Colab

1. Upload `notebooks/OralGuard_Colab.ipynb` to Google Colab (`Runtime -> Change runtime type -> T4 GPU` recommended).
2. Upload your dataset either as a folder in `MyDrive/OralGuard/dataset/raw/` OR upload a `.zip` when prompted in Section 3.
3. Run Sections 1–17 in order. Saved models are automatically reloaded on subsequent sessions unless `FORCE_RETRAIN_*` is set to `True`.
4. Copy the generated public Cloudflare Tunnel URL from Section 14 to open the mobile UI (`/`) on Android phones and the monitoring dashboard (`/dashboard`) on a laptop.

---

## 5. Manual Checklist for Four Physical Android Devices

Automated simulation inside Colab verifies concurrent request handling and session isolation, **not** physical Android hardware. To verify with four physical phones:

1. Start Sections 11–14 in Colab and copy the `https://...trycloudflare.com` URL.
2. Open the URL in Chrome on 4 Android phones.
3. Assign distinct Session IDs: `PHONE-01`, `PHONE-02`, `PHONE-03`, `PHONE-04`.
4. Capture/upload a different image on each phone and tap **Submit for Screening** simultaneously.
5. Confirm each phone displays a unique Request ID and only its own Session ID history.
6. Refresh `/dashboard` on your laptop and confirm 4 unique sessions and 4 completed SQLite records appear.

---

## 6. Security Notes

- No hardcoded tokens, API keys, or Google Drive credentials.
- Upload validation enforces max file size, allowed extensions (`.jpg`, `.jpeg`, `.png`, `.webp`), MIME types, and Pillow image byte verification.
- Uploaded files are saved under random UUID filenames (never user-supplied filenames).
- Temporary Cloudflare Tunnel URLs expire when the Colab cell/runtime stops.
- Do not submit real patient-identifiable photographs to a public temporary tunnel demo.
