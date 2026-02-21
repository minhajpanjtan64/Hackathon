import os
import re
import json
from datetime import datetime, date
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image

import gradio as gr
import easyocr
from rapidfuzz import fuzz, process

try:
    from groq import Groq
except Exception:
    Groq = None


DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_CSV_PATH = "data.csv"  # you saved it as data.csv in repo root

_OCR_READER = None
_DB = None


def load_ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


def load_db(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Robust CSV loader:
    - Works with your current file name: data.csv
    - Avoids crashes from malformed lines (commas inside fields) by skipping bad lines
    - Ensures required columns exist
    """
    global _DB
    if _DB is not None:
        return _DB

    expected_cols = ["brand_name", "active_ingredient", "strength", "dosage_form", "notes"]

    if not os.path.exists(csv_path):
        empty = pd.DataFrame(columns=expected_cols)
        empty["brand_norm"] = []
        empty["api_norm"] = []
        empty["strength_norm"] = []
        empty["form_norm"] = []
        _DB = empty
        return _DB

    # Robust read: skip malformed rows instead of crashing
    df = pd.read_csv(
        csv_path,
        engine="python",
        on_bad_lines="skip",
    ).fillna("")

    for col in expected_cols:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(str)

    df["brand_norm"] = df["brand_name"].str.lower().str.strip()
    df["api_norm"] = df["active_ingredient"].str.lower().str.strip()
    df["strength_norm"] = df["strength"].str.lower().str.replace(" ", "").str.strip()
    df["form_norm"] = df["dosage_form"].str.lower().str.strip()

    _DB = df
    return _DB


def get_groq_key() -> Optional[str]:
    return os.getenv("GROQ_API_KEY")


def get_groq_client() -> Optional["Groq"]:
    key = get_groq_key()
    if not key or Groq is None:
        return None
    return Groq(api_key=key)


def groq_explain_json(
    *,
    brand: str,
    api: str,
    strength: str,
    form: str,
    ocr_excerpt: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> Dict[str, object]:
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq not configured. Add GROQ_API_KEY in Space Settings → Secrets.")

    excerpt = (ocr_excerpt or "").strip()[:1200]

    system = (
        "You are a careful clinical-information assistant. Educational info only; not medical advice. "
        "Do NOT provide dosing instructions. Do NOT diagnose. Do NOT make definitive authenticity claims. "
        "Return STRICT JSON only."
    )

    user = f"""
brand_name: {brand}
active_ingredient: {api}
strength: {strength}
dosage_form: {form}
ocr_text_excerpt: {excerpt}

Return STRICT JSON with keys:
plain_summary: string
red_flags: array of strings
questions_to_ask_pharmacist: array of strings
safe_next_steps: array of strings

Rules:
- No dosage instructions.
- No "this is fake/real" claims; only "possible concerns".
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=450,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


# -----------------------------
# OCR + parsing
# -----------------------------
STRENGTH_RE = re.compile(r"(?P<val>\d+(\.\d+)?)\s*(?P<unit>mg|mcg|g|ml)\b", flags=re.IGNORECASE)
EXP_RE = re.compile(
    r"\b(exp|expiry|expires)\b[:\-\s]*([0-3]?\d[\/\-\.\s][01]?\d[\/\-\.\s](\d{2}|\d{4})|[01]?\d[\/\-\.\s](\d{2}|\d{4})|(\d{2}|\d{4}))",
    flags=re.IGNORECASE,
)
BATCH_RE = re.compile(r"\b(batch|b\.?\s*no|bno)\b[:\-\s]*([a-z0-9\-\/]+)", flags=re.IGNORECASE)


def run_ocr(pil_image: Image.Image) -> List[Tuple[str, float]]:
    reader = load_ocr_reader()
    rgb = np.array(pil_image.convert("RGB"))
    results = reader.readtext(rgb)
    items: List[Tuple[str, float]] = []
    for _, text, conf in results:
        t = (text or "").strip()
        if t:
            items.append((t, float(conf)))
    return items


def estimate_overall_confidence(ocr_items: List[Tuple[str, float]]) -> float:
    if not ocr_items:
        return 0.0
    confs = sorted([c for _, c in ocr_items])
    k = max(1, int(0.1 * len(confs)))
    trimmed = confs[k: len(confs) - k] if len(confs) > 2 * k else confs
    return float(np.mean(trimmed)) if trimmed else float(np.mean(confs))


def parse_fields(ocr_items: List[Tuple[str, float]]) -> Dict[str, str]:
    joined = " \n".join([t for t, _ in ocr_items])

    strengths = []
    for m in STRENGTH_RE.finditer(joined):
        strengths.append(f"{m.group('val')} {m.group('unit').lower()}")

    exp_match = EXP_RE.search(joined)
    expiry_raw = exp_match.group(2).strip() if exp_match else ""

    batch_match = BATCH_RE.search(joined)
    batch_raw = batch_match.group(2).strip() if batch_match else ""

    return {
        "strength_guess": strengths[0] if strengths else "",
        "expiry_guess": expiry_raw,
        "batch_guess": batch_raw,
        "ocr_joined": joined,
    }


def normalize_strength(s: str) -> str:
    return (s or "").lower().replace(" ", "").strip()


def try_parse_date_loose(s: str) -> Optional[date]:
    if not s:
        return None
    s = re.sub(r"\s+", "", s.strip()).replace(".", "/").replace("-", "/")
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%m/%Y", "%m/%y", "%Y", "%y"):
        try:
            dt = datetime.strptime(s, fmt)
            if fmt in ("%Y", "%y"):
                return date(dt.year, 12, 31)
            if fmt in ("%m/%Y", "%m/%y"):
                y, m = dt.year, dt.month
                ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
                first_next = date(ny, nm, 1)
                return first_next.fromordinal(first_next.toordinal() - 1)
            return dt.date()
        except Exception:
            continue
    return None


def find_best_brand_match(db: pd.DataFrame, query_text: str) -> Tuple[Optional[pd.Series], int]:
    if db.empty:
        return None, 0
    if not query_text.strip():
        return None, 0
    match = process.extractOne(query_text, db["brand_name"].tolist(), scorer=fuzz.WRatio)
    if not match:
        return None, 0
    _, score, idx = match
    return db.iloc[idx], int(score)


def find_substitutes(db: pd.DataFrame, active_ingredient: str, strength: str, top_k: int = 10) -> pd.DataFrame:
    if db.empty:
        return db
    api_norm = (active_ingredient or "").lower().strip()
    strength_norm = normalize_strength(strength)

    candidates = db[db["api_norm"] == api_norm].copy()
    if candidates.empty:
        return candidates

    candidates["strength_match"] = (candidates["strength_norm"] == strength_norm).astype(int)
    candidates = candidates.sort_values(["strength_match", "brand_name"], ascending=[False, True])
    return candidates.head(top_k)[["brand_name", "active_ingredient", "strength", "dosage_form", "notes"]]


def build_warnings(expiry_guess: str, strength_guess: str) -> List[Dict[str, str]]:
    warnings: List[Dict[str, str]] = []
    exp_dt = try_parse_date_loose(expiry_guess)

    if expiry_guess and exp_dt:
        if exp_dt < date.today():
            warnings.append({"level": "HIGH", "message": f"Expired: {exp_dt.isoformat()} (do not use)."})
        else:
            warnings.append({"level": "OK", "message": f"Expiry detected: {exp_dt.isoformat()} (verify manually)."})
    elif expiry_guess and not exp_dt:
        warnings.append({"level": "MED", "message": f"Expiry detected but could not parse: '{expiry_guess}'. Verify manually."})
    else:
        warnings.append({"level": "MED", "message": "Expiry not detected. Verify expiry before use."})

    if strength_guess:
        warnings.append({"level": "OK", "message": f"Strength detected: {strength_guess} (verify manually)."})
    else:
        warnings.append({"level": "MED", "message": "Strength not detected clearly. Confirm manually."})

    return warnings


def analyze_medicine(image, typed_name: str, input_mode: str, use_ai: bool, model: str, show_ocr: bool):
    db = load_db()

    if db.empty:
        return (
            "### Missing dataset\n"
            f"Could not find **{DEFAULT_CSV_PATH}** in the repo.\n\n"
            "Fix: Upload your CSV as `data.csv` (repo root).",
            {"error": "dataset_missing", "expected_path": DEFAULT_CSV_PATH},
            pd.DataFrame(),
            [{"level": "HIGH", "message": f"Dataset missing: upload {DEFAULT_CSV_PATH}"}],
            "",
            {},
        )

    ocr_items: List[Tuple[str, float]] = []
    parsed: Dict[str, object] = {"strength_guess": "", "expiry_guess": "", "batch_guess": "", "ocr_joined": ""}
    query_text = ""

    if input_mode == "Upload Image (OCR)":
        if image is None:
            return "Upload an image first.", {}, pd.DataFrame(), [], "", {}
        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image.astype("uint8"))
        elif isinstance(image, Image.Image):
            pil_img = image
        else:
            pil_img = Image.open(image)

        try:
            ocr_items = run_ocr(pil_img)
        except Exception as e:
            return (
                f"### OCR error\n{e}",
                {"error": str(e)},
                pd.DataFrame(),
                [{"level": "HIGH", "message": "OCR failed. Try typed mode or use a clearer image."}],
                "",
                {},
            )

        parsed.update(parse_fields(ocr_items))
        parsed["overall_ocr_confidence"] = estimate_overall_confidence(ocr_items)
        query_text = str(parsed.get("ocr_joined", ""))
    else:
        query_text = (typed_name or "").strip()
        parsed["ocr_joined"] = query_text
        parsed["overall_ocr_confidence"] = 0.0

    row, score = find_best_brand_match(db, query_text) if query_text else (None, 0)

    ocr_md = ""
    if show_ocr and ocr_items:
        ocr_md = "\n".join([f"- {t} (conf {c:.2f})" for t, c in ocr_items[:80]])

    if row is None:
        warnings = build_warnings(str(parsed.get("expiry_guess", "")), str(parsed.get("strength_guess", "")))
        identified_md = (
            "### Result\n"
            "**No confident match found.**\n\n"
            f"- Match score: **{score}/100**\n"
            f"- OCR confidence (approx): **{parsed.get('overall_ocr_confidence', 0.0):.2f}**\n"
            "\nTip: Try typing a brand like **Panadol** to test quickly."
        )
        return identified_md, parsed, pd.DataFrame(), warnings, ocr_md, {}

    brand = str(row.get("brand_name", ""))
    api = str(row.get("active_ingredient", ""))
    strength = str(row.get("strength", ""))
    form = str(row.get("dosage_form", ""))
    notes = str(row.get("notes", ""))

    identified_md = (
        "### Identified medicine\n"
        f"- **Brand:** {brand}\n"
        f"- **Active ingredient (API):** {api}\n"
        f"- **Strength:** {strength}\n"
        f"- **Form:** {form}\n"
        f"- **Notes:** {notes}\n"
        f"- **Match score:** {score}/100\n"
    )

    subs = find_substitutes(db, api, strength, top_k=10)
    warnings = build_warnings(str(parsed.get("expiry_guess", "")), str(parsed.get("strength_guess", "")) or strength)

    ai_payload: Dict[str, object] = {}
    if use_ai:
        try:
            ai_payload = groq_explain_json(
                brand=brand,
                api=api,
                strength=strength,
                form=form,
                ocr_excerpt=str(parsed.get("ocr_joined", "")),
                model=model or DEFAULT_GROQ_MODEL,
            )
        except Exception as e:
            ai_payload = {"error": str(e)}

    return identified_md, parsed, subs, warnings, ocr_md, ai_payload


DESCRIPTION = """
# DawaCheck PK — AI Medicine Scanner & Substitute Finder

Upload a medicine box/strip photo (OCR) **or** type a brand name.
The app extracts packaging info (expiry/strength/batch), finds the closest match from your dataset (`data.csv`),
suggests substitutes with the same active ingredient, and (optionally) generates user-friendly guidance using Groq.

**Disclaimer:** Informational only. Not medical advice.
"""

with gr.Blocks(title="DawaCheck PK") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            input_mode = gr.Radio(
                choices=["Upload Image (OCR)", "Type Medicine Name"],
                value="Upload Image (OCR)",
                label="Input mode",
            )
            image = gr.Image(type="numpy", label="Upload medicine image", height=280)
            typed_name = gr.Textbox(label="Type brand name (optional)", placeholder="e.g., Panadol, Brufen, Augmentin")

            use_ai = gr.Checkbox(value=True, label="Use AI explanation (Groq)")
            model = gr.Dropdown(
                choices=[DEFAULT_GROQ_MODEL, "llama-3.1-70b-versatile"],
                value=DEFAULT_GROQ_MODEL,
                label="Groq model",
            )
            show_ocr = gr.Checkbox(value=True, label="Show OCR raw text")
            run_btn = gr.Button("Analyze", variant="primary")

            gr.Markdown(
                f"""
**Dataset**
- File you are using: `{DEFAULT_CSV_PATH}`
- If your CSV contains commas inside text fields, the loader will skip broken rows to avoid crashing.
"""
            )

        with gr.Column(scale=1):
            identified_md = gr.Markdown(label="Identified")
            extracted_json = gr.JSON(label="Extracted fields (parsed)")
            substitutes_df = gr.Dataframe(label="Substitutes (same ingredient)", wrap=True)
            warnings_json = gr.JSON(label="Warnings")
            ocr_text = gr.Markdown(label="OCR text (first ~80 lines)")
            ai_json = gr.JSON(label="AI output (Groq JSON)")

    run_btn.click(
        fn=analyze_medicine,
        inputs=[image, typed_name, input_mode, use_ai, model, show_ocr],
        outputs=[identified_md, extracted_json, substitutes_df, warnings_json, ocr_text, ai_json],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), ssr_mode=False)