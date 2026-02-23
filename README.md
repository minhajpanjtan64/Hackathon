# Hackathon
# DawaCheck AI (PK) — Medicine Scanner & Safety Guide

DawaCheck AI is a patient-friendly web app that helps you **understand a medicine** by scanning its packaging (OCR) or by typing the medicine name. It summarizes the **active ingredients**, highlights key **warnings**, checks for **expiry/batch/strength** text on the pack, and suggests **safe alternatives** (LLM-first). The app is designed for educational use and quick verification—especially helpful for patients, caregivers, and students.

## What this app does

- **OCR Scan (Image Upload):** Upload a photo of a medicine box/strip and the app extracts text using OCR.
- **Medicine Understanding (AI):** Uses an LLM (via Groq) to interpret the extracted text and generate:
  - ingredients (active ingredients if present)
  - common uses (high-level)
  - safety warnings and precautions
  - “how to use” guidance (non-dosing, label-first)
- **Packaging Checks:** Detects (when visible on the pack):
  - **Expiry** (and flags if expired)
  - **Batch/Lot**
  - **Strength** (e.g., 500 mg)
- **Alternatives (LLM-first):**
  - **Same active ingredient** suggestions (generic-level guidance)
  - **Other possible therapeutic options** (shown with strong “confirm with doctor/pharmacist” warnings)
- **Dataset Support (only when needed):**
  - Adds **brand examples** from the included dataset if an ingredient match is available.

## How it works (high level)

1. **Input:** You upload an image (OCR) or type the medicine name.
2. **Extraction:** OCR text is collected and cleaned.
3. **AI analysis:** The LLM extracts structured “facts” (ingredient, form, strength, etc.).
4. **Checks:** Basic rule-based parsing identifies expiry/batch/strength from the text.
5. **Output:** Results are shown in separate tabs (Summary, Ingredients, Safety, Uses, How-to, Alternatives).

## Tabs in the app

- **Summary:** Confidence + quick one-line overview + expiry/batch/strength checks
- **Ingredients:** Active ingredients and what’s confirmed/not confirmed
- **Safety:** Key warnings and precautions
- **Uses:** Common uses (non-diagnostic)
- **How-to:** Safe guidance (no dosing schedules; follow label/prescriber)
- **Alternatives:** AI-first alternatives + dataset brand examples (if found)
- **Advanced:** OCR/evidence text (optional)

## Tech stack

- **Frontend/App:** Gradio
- **OCR:** EasyOCR
- **AI (LLM):** Groq API (configurable model)
- **Dataset:** CSV-based (local) for optional brand examples
- **Language Support:** English, Roman Urdu, اردو (output language preference)

## Setup (Local)

### 1) Clone and install
```bash
git clone https://github.com/minhajpanjtan64/Hackathon.git
cd Hackathon
pip install -r requirements.txt
```

### 2) Add Groq API key
Set environment variable:
```bash
export GROQ_API_KEY="YOUR_KEY"
```

On Windows (PowerShell):
```powershell
setx GROQ_API_KEY "YOUR_KEY"
```

### 3) Run
```bash
python app.py
```

## Hugging Face Space setup

1. Add `GROQ_API_KEY` in **Space → Settings → Secrets**
2. Push code to the Space repo (or connect via git)
3. Space will build and deploy automatically

## Important safety notes

- This app provides **educational information only** and is **not medical advice**.
- It does **not** replace a doctor or pharmacist.
- Do **not** rely on this app for dosing schedules or diagnosis.
- Always verify medicine identity and expiry before use.
- If the medicine may be an antibiotic or prescription-only drug, use it **only if prescribed**.

## Roadmap / Future improvements

- Better OCR quality checks (blur detection, rotation, cropping hints)
- More robust ingredient parsing (multi-ingredient packs, salt forms)
- Stronger dataset normalization + verified sources for brands
- Optional barcode/QR scanning for improved identification

## License

Add your preferred license here (MIT / Apache-2.0 / etc.). If you want, tell me which license you prefer and I’ll format it properly.
