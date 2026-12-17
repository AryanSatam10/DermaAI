# DermaTrust AI: Uncertainty-Aware Skin Lesion Triage

DermaTrust AI is a clinical decision-support prototype that classifies dermatoscopic images of skin lesions into the seven diagnostic classes of the **HAM10000** dataset. A plain classifier only gives a label. This system is also built to **know when it shouldn't be trusted**: it calibrates its confidence, measures its own uncertainty, rejects images that don't look like dermatoscopy, and routes every case to one of three triage tiers so that a physician sees the uncertain and risky cases first.

The project covers the full lifecycle: a three-backbone deep-learning ensemble, probability calibration, Monte Carlo dropout uncertainty, out-of-distribution (OOD) detection, visual explanations, a bias scorecard tracked across development phases, and an expert-feedback loop that feeds corrected labels back into training. It's served as a multi-page **Streamlit** application.

> ⚠️ **Research prototype, not a medical device.** It hasn't been clinically validated and must not be used to diagnose anyone.

---

## Why it matters

Skin cancers such as melanoma are far more treatable when caught early, but dermatologist time is limited. A useful triage tool has to do more than be accurate on average:

- **The data is heavily imbalanced.** About two-thirds of HAM10000 is benign nevi, so a model can score high accuracy while missing rare but dangerous classes. We track **balanced accuracy** and **per-class sensitivity** rather than headline accuracy.
- **Overconfident errors are dangerous.** The system has to say "I'm not sure" (FLAG) or "this isn't a valid scan" (REJECT) instead of guessing.
- **Clinicians need to see why.** Heatmaps show which image regions drove the prediction.

---

## How it works

```mermaid
flowchart LR
    A["Dermatoscopic image"] --> B["Preprocessing<br/>hair removal, resize 224,<br/>normalise"]
    B --> C1["EfficientNet-B4"]
    B --> C2["DenseNet-121"]
    B --> C3["ViT-B/16"]
    C1 --> D["Concatenated<br/>3,584-d embedding"]
    C2 --> D
    C3 --> D
    D --> E["Meta-learner MLP<br/>+ temperature scaling"]
    E --> F["MC Dropout<br/>30 stochastic passes"]
    D --> G["OOD check<br/>Mahalanobis OR energy"]
    F --> H{"Triage"}
    G --> H
    H --> R["REJECT<br/>out-of-distribution"]
    H --> FL["FLAG<br/>uncertain: physician review"]
    H --> AC["ACCEPT<br/>confident"]
    FL --> X["Expert confirm / override<br/>SQLite audit log"]
    AC --> X
    X --> Y["Active-learning batch<br/>retrain meta-learner"]
```

| Stage | What it does |
|---|---|
| **Preprocessing** | DullRazor-style hair removal (morphological black-hat filter + inpainting), resize to 224×224, normalisation with dataset-specific mean/std |
| **Feature extraction** | Three pretrained backbones (via `timm`), each fine-tuned on HAM10000: EfficientNet-B4, DenseNet-121, ViT-B/16. Their embeddings are concatenated into one 3,584-dimensional vector |
| **Ensemble meta-learner** | MLP (3584 → 512 → 128 → 7) with BatchNorm, GELU and dropout |
| **Calibration** | Temperature scaling (T ≈ 0.62) so that predicted probabilities match observed accuracy |
| **Uncertainty** | Monte Carlo dropout: dropout stays active at inference and the model runs 10–50 times (default 30). Predictive variance and entropy measure how much the model disagrees with itself |
| **OOD detection** | Mahalanobis distance to the class centroids in embedding space, plus an energy score. If either fires, the image is rejected (a deliberately conservative OR-gate) |
| **Triage** | **REJECT** if OOD · **ACCEPT** if uncertainty is below a calibrated low threshold · **FLAG** otherwise |
| **Explainability** | Activation heatmap from DenseNet-121's final feature maps, overlaid on the image. An earlier Grad-CAM version (kept, commented out, in `inference.py`) was replaced because gradients through the ensemble meta-learner were too noisy to be useful |
| **Human-in-the-loop** | Clinicians confirm or override each prediction. Overrides are logged to SQLite with an image archive, and `extract_active_learning.py` packages them as a corrected-label batch for retraining the meta-learner |

### Application pages

- **Triage Engine:** single or batch upload. Cases are queued with REJECT and FLAG first. Each case shows the prediction, a confidence gauge, class probabilities, uncertainty, OOD scores and the heatmap. The page generates a **PDF clinical report** for download or email (Gmail SMTP over TLS). Patient identifiers typed into the form are printed only on that PDF and are never stored in the database.
- **Quality Assurance:** the bias scorecard from every development phase (see *Results*) with comparison charts.
- **Clinical Audit Log:** every expert confirmation and override, with the archived image.
- **System Architecture:** an in-app summary of the pipeline.

---

## Results

All metrics come from `results/bias_scorecard.csv`. Final numbers are on the held-out test split.

### Development progression

| Phase | Overall accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Phase 2: baseline (before class balancing) | 84.7% | 64.9% | 0.670 |
| Phase 3: class-balanced EfficientNet-B4 | 53.5% | 69.1% | 0.461 |
| Phase 4: DenseNet-121 alone | 60.9% | 74.0% | 0.543 |
| Phase 4: ViT-B/16 alone | 64.3% | 73.3% | 0.608 |
| Phase 4: three-backbone ensemble | 73.3% | 75.3% | 0.671 |
| **Phase 7: final model (held-out test)** | **71.8%** | **76.2%** | **0.697** |

The baseline's high accuracy came mostly from predicting the majority class (nevi). Rebalancing the training (weighted random sampling and focal loss, γ = 2) gave up headline accuracy in return for better detection of the rare classes. The three-backbone ensemble then recovered most of the lost overall accuracy. From baseline to final model, balanced accuracy rose from 64.9% to 76.2%.

### Final per-class performance (held-out test)

| Class | Sensitivity | Specificity | AUROC |
|---|---|---|---|
| Melanocytic nevi (nv) | 70.2% | 92.8% | 0.936 |
| **Melanoma (mel)** | **74.9%** | **82.9%** | **0.896** |
| Benign keratosis (bkl) | 71.3% | 92.8% | 0.933 |
| Basal cell carcinoma (bcc) | 85.9% | 97.8% | 0.966 |
| Actinic keratosis (akiec) | 65.4% | 98.6% | 0.906 |
| Vascular lesion (vasc) | 81.0% | 99.8% | 0.995 |
| Dermatofibroma (df) | 85.0% | 99.5% | 0.995 |

### Reliability

- **Calibration:** temperature scaling cut the expected calibration error (ECE) from 0.193 to 0.076 (0.080 on the test set).
- **Uncertainty is informative:** predictions the system would auto-ACCEPT were correct **82.7%** of the time, against **59.6%** for those it would FLAG. The uncertainty signal really does separate trustworthy predictions from doubtful ones.
- **OOD detection:** on the development OOD set, the Mahalanobis detector separated in-distribution from out-of-distribution images perfectly (AUROC 1.00, FPR@95 0.00). The energy score alone performed poorly (AUROC 0.39), so the combined OR-gate is kept as a conservative safety layer.

### Honest reading of these numbers

- Melanoma **precision is 0.35**: many lesions flagged as melanoma are benign. For a screening tool we deliberately favour sensitivity (missing a melanoma costs more than a false alarm), but this would need improvement before real use.
- Results come from a single dataset split. Cross-validation and an external test set (for example other ISIC years) are the obvious next steps.

---

## Tech stack

| Area | Technology |
|---|---|
| Deep learning | PyTorch, `timm` (EfficientNet-B4, DenseNet-121, ViT-B/16), Albumentations |
| Classical ML / stats | scikit-learn, NumPy, SciPy (calibration, Mahalanobis OOD, metrics) |
| Image processing | OpenCV (hair removal, heatmap overlays), Pillow |
| Application | Streamlit, Plotly (gauges and charts), fpdf2 (PDF reports), SQLite (audit log), smtplib |
| Training environment | Google Colab, developed in numbered phases |
| Model hosting | Hugging Face Hub (weights downloaded by `download_checkpoints.py`) |
| Hardware support | Runs on CUDA, Apple Silicon (MPS) or CPU, detected automatically |

---

## Running it locally

**Prerequisites:** Python 3.11+. A GPU is optional; CPU inference works but is slower with many MC-dropout passes.

```bash
git clone https://github.com/AryanSatam10/DermaAI.git
cd DermaAI

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python download_checkpoints.py    # fetches trained weights from Hugging Face into ./checkpoints
streamlit run app.py
```

The app expects these files after the download:

```
checkpoints/effb4_phase3_best.pt        checkpoints/ensemble_meta_v10.pt
checkpoints/densenet121_phase4_best.pt  checkpoints/temperature_scalar.pt
checkpoints/vit_phase4_best.pt
embeddings/mahalanobis_class_means.npy  embeddings/mahalanobis_cov_inv.npy
```

Sample images to try are in `demo_images/` and in `Tested_images/<class>/`, with matching screenshots of the app's output in `Test_Results/`.

**Optional, emailing reports:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in a sender Gmail address and an [app password](https://support.google.com/accounts/answer/185833). This file is git-ignored.

---

## Project structure

```
DermaAI/
├── app.py                       # Streamlit application (4 pages)
├── inference.py                 # Model loading, preprocessing, ensemble, MC dropout, OOD, heatmaps
├── download_checkpoints.py      # Pulls trained weights from Hugging Face
├── extract_active_learning.py   # Packages expert overrides for retraining
├── data/label_map.json
├── results/
│   ├── bias_scorecard.csv       # Metrics for every development phase
│   ├── uncertainty_thresholds.json, ood_detectors.json
│   ├── clinical_feedback.db     # SQLite expert-feedback log
│   └── feedback_images/
├── outputs/                     # Evaluation figures (confusion matrix, reliability diagrams, ...)
├── active_learning_batch/       # Exported expert-corrected cases
├── demo_images/, Tested_images/ # HAM10000 sample images
└── Test_Results/                # Screenshots of predictions per class
```

---

## Dataset and credits

Trained and evaluated on **HAM10000**: 10,015 dermatoscopic images across seven diagnostic categories, released under **CC BY-NC 4.0** for non-commercial research.

> Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

Sample images in this repository (`ISIC_*.jpg`) come from that dataset via the ISIC Archive and keep its license.

---

## Limitations and responsible use

- **Not a medical device.** No regulatory clearance and no prospective clinical validation.
- **Population bias.** HAM10000 comes mainly from two centres (Austria and Australia) and is dominated by lighter skin types. Performance on darker skin tones is unknown and probably worse. The "bias scorecard" here tracks **class** imbalance, not skin-tone fairness, which would need a dataset with skin-type labels (such as Fitzpatrick17k) to measure.
- **Single split.** The reported metrics haven't yet been confirmed with cross-validation or an external test set.
- **Prototype infrastructure.** SQLite and Gmail SMTP are fine for a demo. A real deployment would need a secure clinical datastore, authentication, and a GDPR-compliant way to handle patient data.

---

## Team

- **Prasiddhi Agarwal**: [GitHub](https://github.com/PrasiddhiA)
- **Aryan Satam**: [GitHub](https://github.com/AryanSatam10)

· Model weights on [Hugging Face](https://huggingface.co/aryan100ddede/DermaAI)

