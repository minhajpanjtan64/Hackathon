import os
import re
import json
from datetime import datetime, date
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

import gradio as gr
import easyocr
from rapidfuzz import fuzz, process

try:
    from groq import Groq
except Exception:
    Groq = None


# -----------------------------
# Config
# -----------------------------
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DATASET_PATH = "data/medicines_pk.csv"

THEMES = {
    "Light": gr.themes.Soft(),
    "Dark": gr.themes.Base(),
}

LANGUAGES = ["English", "Roman Urdu", "اردو"]


# -----------------------------
# Lazy singletons
# -----------------------------
_OCR_READER = None
_DB = None


def load_ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


def load_db(csv_path: str = DATASET_PATH) -> pd.DataFrame:
    global _DB
    if _DB is not None:
        return _DB

    expected_cols = [
        "brand_name",
        "active_ingredient",
        "strength",
        "dosage_form",
        "drug_class",
        "rx_otc",
        "notes",
    ]

    if not os.path.exists(csv_path):
        # Return empty but structured DF so app doesn't crash
        df = pd.DataFrame(columns=expected_cols)
        df["brand_norm"] = []
        df["api_norm"] = []
        df["strength_norm"] = []
        df["form_norm"] = []
        _DB = df
        return _DB

    df = pd.read_csv(csv_path, engine="python", on_bad_lines="skip").fillna("")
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


# -----------------------------
# Groq
# -----------------------------
def get_groq_client() -> Optional["Groq"]:
    key = os.getenv("GROQ_API_KEY")
    if not key or Groq is None:
        return None
    return Groq(api_key=key)


def groq_extract_facts(
    *,
    input_text: str,
    preferred_language: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> Dict[str, object]:
    """
    Returns structured facts (JSON) internally.
    We will NOT display this JSON to the user directly.
    """
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq not configured. Add GROQ_API_KEY in Space Settings → Secrets.")

    input_text = (input_text or "").strip()[:1800]

    system = (
        "You are a careful medical-information assistant for patients. Educational info only; not medical advice. "
        "Do NOT provide dosing instructions or schedules. Do NOT diagnose. "
        "When uncertain, say unknown. Use only information supported by the input text when possible."
        "Return STRICT JSON only."
    )

    user = f"""
Task: Extract medicine information from the text below (OCR text or user-typed text).

Text:
{input_text}

Return STRICT JSON with keys:
- medicine_name: string (brand or generic if found, else "unknown")
- active_ingredients: array of strings (e.g., ["Paracetamol"] or ["Amoxicillin", "Clavulanate"])
- strength: string (e.g., "500 mg" or "120 mg/5 ml" or "unknown")
- dosage_form: string (e.g., "tablet", "capsule", "syrup", "cream", "inhaler", else "unknown")
- drug_class: string (e.g., "NSAID", "antibiotic", "antihistamine", else "unknown")
- common_uses: array of strings (2 to 4 short bullets)
- key_warnings: array of strings (3 to 6 short bullets, patient-safe)
- rx_otc_guess: string ("OTC", "Rx", or "unknown")
- ingredients_other_if_visible: array of strings (inactive ingredients ONLY if explicitly visible in text; else empty array)
- confidence_reason: string (one sentence why confident or not)

Rules:
- No dosing instructions.
- If antibiotic/controlled medicine suspected, warn "use only with prescription".
- Keep concise.
Preferred output language for the values: {preferred_language}
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=650,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def groq_generate_patient_view(
    *,
    facts: Dict[str, object],
    expiry_status: str,
    batch_status: str,
    strength_status: str,
    language: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> Dict[str, str]:
    """
    Generates nicely formatted markdown sections (not JSON shown to user).
    Returns dict with markdown strings for each tab.
    """
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq not configured. Add GROQ_API_KEY in Space Settings → Secrets.")

    system = (
        "You are a patient-friendly assistant. Educational info only; not medical advice. "
        "Do NOT provide dosing instructions. Do NOT diagnose."
    )

    user = f"""
Create patient-friendly output in {language} using the extracted facts below.
Keep it short and clear. Do NOT include dosing instructions.

Facts (may include unknowns):
{json.dumps(facts, ensure_ascii=False)}

Packaging checks:
- expiry_status: {expiry_status}
- batch_status: {batch_status}
- strength_status: {strength_status}

Return plain text with these sections separated by headings exactly:
[SUMMARY]
[INGREDIENTS]
[SAFETY]
[USES]
[HOW_TO_TAKE_MINIMUM]
[ALTERNATIVES_GUIDANCE]

Rules:
- HOW_TO_TAKE_MINIMUM: only minimum safe guidance (follow label/doctor; do not exceed; stop if allergy; antibiotics need prescription).
- If unknown values, say "Not confirmed from image/text".
- Alternatives guidance must mention: same active ingredient + same strength + same form; confirm with pharmacist.
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.25,
        max_tokens=700,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = resp.choices[0].message.content or ""
    return split_sections(text)


def split_sections(text: str) -> Dict[str, str]:
    sections = {
        "SUMMARY": "",
        "INGREDIENTS": "",
        "SAFETY": "",
        "USES": "",
        "HOW_TO_TAKE_MINIMUM": "",
        "ALTERNATIVES_GUIDANCE": "",
    }
    current = None
    for line in (text or "").splitlines():
        line_stripped = line.strip()
        if line_stripped in [f"[{k}]" for k in sections.keys()]:
            current = line_stripped.strip("[]")
            continue
        if current:
            sections[current] += line + "\n"
    return {k: v.strip() for k, v in sections.items()}


# -----------------------------
# OCR + parsing helpers
# -----------------------------
STRENGTH_RE = re.compile(r"(?P<val>\d+(\.\d+)?)\s*(?P<unit>mg|mcg|g|ml)\b", flags=re.IGNORECASE)
BATCH_RE = re.compile(r"\b(batch|lot|b\.?\s*no|bno)\b[:\-\s]*([a-z0-9\-\/]+)", flags=re.IGNORECASE)
EXP_RE = re.compile(
    r"\b(exp|expiry|expires)\b[:\-\s]*([0-3]?\d[\/\-\.\s][01]?\d[\/\-\.\s](\d{2}|\d{4})|[01]?\d[\/\-\.\s](\d{2}|\d{4})|(\d{2}|\d{4}))",
    flags=re.IGNORECASE,
)


def preprocess_image(pil: Image.Image) -> Image.Image:
    # Light preprocessing for better OCR, fast on CPU
    img = pil.convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.35)
    img = ImageEnhance.Sharpness(img).enhance(1.2)
    img = img.filter(ImageFilter.DETAIL)
    return img


def run_ocr(pil_image: Image.Image) -> List[Tuple[str, float]]:
    reader = load_ocr_reader()
    img = preprocess_image(pil_image)
    rgb = np.array(img)
    results = reader.readtext(rgb)
    out: List[Tuple[str, float]] = []
    for _, text, conf in results:
        t = (text or "").strip()
        if t:
            out.append((t, float(conf)))
    return out


def ocr_join(ocr_items: List[Tuple[str, float]]) -> str:
    return "\n".join([t for t, _ in ocr_items])


def overall_confidence(ocr_items: List[Tuple[str, float]]) -> float:
    if not ocr_items:
        return 0.0
    return float(np.mean([c for _, c in ocr_items]))


def parse_pack_fields(text: str) -> Dict[str, str]:
    text = text or ""
    strength = ""
    m = STRENGTH_RE.search(text)
    if m:
        strength = f"{m.group('val')} {m.group('unit').lower()}"

    batch = ""
    mb = BATCH_RE.search(text)
    if mb:
        batch = mb.group(2).strip()

    expiry_raw = ""
    me = EXP_RE.search(text)
    if me:
        expiry_raw = me.group(2).strip()

    return {
        "strength_guess": strength,
        "batch_guess": batch,
        "expiry_guess": expiry_raw,
    }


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


def packaging_status(expiry_guess: str, batch_guess: str, strength_guess: str) -> Tuple[str, str, str]:
    # expiry
    if not expiry_guess:
        expiry_status = "Not detected"
    else:
        exp_dt = try_parse_date_loose(expiry_guess)
        if exp_dt is None:
            expiry_status = f"Detected but not parsed: {expiry_guess}"
        elif exp_dt < date.today():
            expiry_status = f"Expired: {exp_dt.isoformat()}"
        else:
            expiry_status = f"Detected: {exp_dt.isoformat()}"

    batch_status = "Detected" if batch_guess else "Not detected"
    strength_status = "Detected" if strength_guess else "Not detected"
    return expiry_status, batch_status, strength_status


# -----------------------------
# Dataset matching (brand and substitutes)
# -----------------------------
def normalize_strength(s: str) -> str:
    return (s or "").lower().replace(" ", "").strip()


def dataset_best_match(db: pd.DataFrame, query: str) -> Tuple[Optional[pd.Series], int]:
    if db.empty or not query.strip():
        return None, 0
    match = process.extractOne(query, db["brand_name"].tolist(), scorer=fuzz.WRatio)
    if not match:
        return None, 0
    _, score, idx = match
    return db.iloc[idx], int(score)


def dataset_substitutes(db: pd.DataFrame, api: str, strength: str, form: str, top_k: int = 8) -> pd.DataFrame:
    if db.empty or not api:
        return pd.DataFrame(columns=["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"])

    api_norm = api.lower().strip()
    s_norm = normalize_strength(strength)
    form_norm = (form or "").lower().strip()

    cand = db[db["api_norm"] == api_norm].copy()
    if cand.empty:
        return pd.DataFrame(columns=["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"])

    cand["strength_match"] = (cand["strength_norm"] == s_norm).astype(int)
    cand["form_match"] = (cand["form_norm"] == form_norm).astype(int)
    cand = cand.sort_values(["form_match", "strength_match", "brand_name"], ascending=[False, False, True])

    return cand.head(top_k)[["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"]]


def df_to_markdown_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No dataset matches found._"
    return df.to_markdown(index=False)


# -----------------------------
# Main handler
# -----------------------------
def analyze(
    image,
    typed_name: str,
    input_mode: str,
    language: str,
    model: str,
    show_advanced: bool,
):
    db = load_db()

    # Build "evidence text" from image OCR or typed input
    ocr_items: List[Tuple[str, float]] = []
    if input_mode == "Upload Image (OCR)":
        if image is None:
            return (
                "Upload an image first.",
                "",
                "",
                "",
                "",
                "",
                "",
            )
        pil_img = Image.fromarray(image.astype("uint8")) if isinstance(image, np.ndarray) else image
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.open(pil_img)

        try:
            ocr_items = run_ocr(pil_img)
        except Exception as e:
            return (
                f"### OCR error\n{e}",
                "",
                "",
                "",
                "",
                "",
                "",
            )

        evidence = ocr_join(ocr_items)
        ocr_conf = overall_confidence(ocr_items)
    else:
        evidence = (typed_name or "").strip()
        ocr_conf = 0.0

    if not evidence.strip():
        return ("Please provide an image or type a medicine name.", "", "", "", "", "", "")

    # Parse pack fields deterministically (from evidence text)
    pack = parse_pack_fields(evidence)
    expiry_status, batch_status, strength_status = packaging_status(
        pack.get("expiry_guess", ""),
        pack.get("batch_guess", ""),
        pack.get("strength_guess", ""),
    )

    # Dataset best match (optional help)
    ds_row, ds_score = dataset_best_match(db, evidence)

    # LLM extract facts
    facts = {}
    patient_sections = {}
    llm_error = ""
    try:
        facts = groq_extract_facts(input_text=evidence, preferred_language=language, model=model)
        patient_sections = groq_generate_patient_view(
            facts=facts,
            expiry_status=expiry_status,
            batch_status=batch_status,
            strength_status=strength_status,
            language=language,
            model=model,
        )
    except Exception as e:
        llm_error = str(e)

    # Confidence label for user
    field_hits = sum(
        1 for k in ["strength_guess", "expiry_guess", "batch_guess"] if (pack.get(k) or "").strip()
    )
    if input_mode == "Type Medicine Name":
        confidence_label = "Medium (typed input)"
    else:
        if ocr_conf >= 0.55 and field_hits >= 2:
            confidence_label = "High"
        elif ocr_conf >= 0.40:
            confidence_label = "Medium"
        else:
            confidence_label = "Low (retake photo recommended)"

    # Prefer dataset row for certain fields if LLM unknown (small guard)
    # We keep it light; LLM remains primary.
    ds_info_md = ""
    if ds_row is not None:
        ds_info_md = (
            f"**Dataset hint:** {ds_row.get('brand_name','')} — "
            f"{ds_row.get('active_ingredient','')} — {ds_row.get('strength','')} — {ds_row.get('dosage_form','')} "
            f"(match score {ds_score}/100)\n"
        )

    # Alternatives: dataset + LLM guidance
    api_for_ds = ""
    strength_for_ds = ""
    form_for_ds = ""
    if isinstance(facts, dict):
        api_list = facts.get("active_ingredients") or []
        if isinstance(api_list, list) and api_list:
            api_for_ds = str(api_list[0]).strip()
        strength_for_ds = str(facts.get("strength") or "").strip()
        form_for_ds = str(facts.get("dosage_form") or "").strip()

    ds_subs = dataset_substitutes(db, api_for_ds.lower(), strength_for_ds, form_for_ds, top_k=8)
    ds_subs_md = df_to_markdown_table(ds_subs)

    # Build markdown outputs
    summary_md = f"""
## DawaCheck PK
**Confidence:** {confidence_label}

**Packaging checks**
- Expiry: {expiry_status}
- Batch: {batch_status}
- Strength: {strength_status}

{ds_info_md if ds_info_md else ""}
""".strip()

    if llm_error:
        # LLM is optional; still show packaging and OCR advanced info
        ingredients_md = f"### AI not available\n{llm_error}"
        safety_md = ""
        uses_md = ""
        how_md = ""
        alternatives_md = f"### Dataset alternatives\n{ds_subs_md}"
    else:
        ingredients_md = f"""
### Ingredients / Chemicals
{patient_sections.get("INGREDIENTS","")}
""".strip()

        safety_md = f"""
### Safety
{patient_sections.get("SAFETY","")}
""".strip()

        uses_md = f"""
### Common uses
{patient_sections.get("USES","")}
""".strip()

        how_md = f"""
### How to take (minimum guidance)
{patient_sections.get("HOW_TO_TAKE_MINIMUM","")}
""".strip()

        alternatives_md = f"""
### Alternatives (Guidance)
{patient_sections.get("ALTERNATIVES_GUIDANCE","")}

### Alternatives (Dataset examples)
{ds_subs_md}
""".strip()

    advanced_md = ""
    if show_advanced:
        advanced_md = f"""
### Advanced (OCR / Input Evidence)
**OCR confidence (avg):** {ocr_conf:.2f}

```text
{evidence[:3500]}