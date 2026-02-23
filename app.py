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
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq not configured. Add GROQ_API_KEY in Space Settings → Secrets.")

    input_text = (input_text or "").strip()[:2000]

    system = (
        "You are a careful medical-information assistant for patients. Educational info only; not medical advice. "
        "Do NOT provide dosing instructions or schedules. Do NOT diagnose. "
        "When uncertain, say unknown. Return STRICT JSON only."
    )

    user = f"""
Task: Extract medicine information from the text below (OCR text or user-typed text).

Text:
{input_text}

Return STRICT JSON with keys:
- medicine_name: string (brand or generic if found; else "unknown")
- active_ingredients: array of strings (empty array if unknown)
- strength: string ("unknown" if not confirmed)
- dosage_form: string ("unknown" if not confirmed)
- drug_class: string ("unknown" if not confirmed)
- common_uses: array of strings (2 to 4)
- key_warnings: array of strings (3 to 6)
- rx_otc_guess: string ("OTC", "Rx", "unknown")
- ingredients_other_if_visible: array of strings (inactive only if visible)
- confidence_reason: string

Rules:
- No dosing instructions.
- If antibiotic/controlled medicine suspected, include warning "use only with prescription".
Preferred language for JSON string values: {preferred_language}
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=750,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def groq_patient_sections(
    *,
    facts: Dict[str, object],
    expiry_status: str,
    batch_status: str,
    strength_status: str,
    language: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> Dict[str, str]:
    """
    LLM-FIRST alternatives:
    - alternatives_ai_md MUST include:
      1) same-ingredient substitutes (generic level)
      2) therapeutic alternatives (if appropriate) WITH strong warnings
    """
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq not configured. Add GROQ_API_KEY in Space Settings → Secrets.")

    system = (
        "You are a patient-friendly assistant. Educational info only; not medical advice. "
        "Do NOT provide dosing instructions. Do NOT diagnose. Return STRICT JSON only."
    )

    user = f"""
Create patient-friendly content in {language}. Keep it concise. Do NOT include dosing instructions.

Facts:
{json.dumps(facts, ensure_ascii=False)}

Packaging checks:
- expiry_status: {expiry_status}
- batch_status: {batch_status}
- strength_status: {strength_status}

Return STRICT JSON with keys:
- ingredients_md: markdown string
- safety_md: markdown string
- uses_md: markdown string
- how_md: markdown string (minimum safe guidance only; no dose schedules)
- alternatives_ai_md: markdown string
- short_summary_line: string (one line)

Alternatives requirements (IMPORTANT):
- Include two sub-sections in alternatives_ai_md:
  1) "Same active ingredient options" (generic-level guidance: same ingredient + strength + form)
  2) "Other possible options (ask pharmacist/doctor)" (therapeutic alternatives ONLY if appropriate)
- If you mention therapeutic alternatives, add a strong warning:
  "Therapeutic alternatives depend on diagnosis and other medicines; confirm with a doctor/pharmacist."
- Avoid brand claims. No dosage schedules.

Rules:
- If unknown values, say "Not confirmed from image/text".
- For antibiotics / controlled medicines: include "use only if prescribed".
"""

    resp = client.chat.completions.create(
        model=model,
        temperature=0.25,
        max_tokens=750,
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
BATCH_RE = re.compile(r"\b(batch|lot|b\.?\s*no|bno)\b[:\-\s]*([a-z0-9\-\/]+)", flags=re.IGNORECASE)
EXP_RE = re.compile(
    r"\b(exp|expiry|expires)\b[:\-\s]*([0-3]?\d[\/\-\.\s][01]?\d[\/\-\.\s](\d{2}|\d{4})|[01]?\d[\/\-\.\s](\d{2}|\d{4})|(\d{2}|\d{4}))",
    flags=re.IGNORECASE,
)


def preprocess_image(pil: Image.Image) -> Image.Image:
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
    """
    Deterministic extraction remains, but it's just for packaging checks and
    for helping the LLM prompt; LLM is primary.
    """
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

    return {"strength_guess": strength, "batch_guess": batch, "expiry_guess": expiry_raw}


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
# Dataset helpers (ONLY when needed)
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
    """
    Return Pakistan brand examples for SAME ACTIVE INGREDIENT.
    strength/form are used to rank, but if missing we still return something.
    """
    if db.empty or not api:
        return pd.DataFrame(columns=["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"])

    api_norm = api.lower().strip()
    s_norm = normalize_strength(strength)
    form_norm = (form or "").lower().strip()

    cand = db[db["api_norm"] == api_norm].copy()
    if cand.empty:
        return pd.DataFrame(columns=["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"])

    cand["strength_match"] = (cand["strength_norm"] == s_norm).astype(int) if s_norm else 0
    cand["form_match"] = (cand["form_norm"] == form_norm).astype(int) if form_norm else 0
    cand = cand.sort_values(["form_match", "strength_match", "brand_name"], ascending=[False, False, True])

    return cand.head(top_k)[["brand_name", "active_ingredient", "strength", "dosage_form", "rx_otc", "notes"]]


def df_to_markdown_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No dataset brand examples found._"
    return df.to_markdown(index=False)


def should_consult_dataset_for_alternatives(facts: Dict[str, object]) -> bool:
    """
    Dataset only when needed:
    - have active ingredient (so we can lookup brands)
    - and either strength/form exists OR we at least want brand examples
    """
    if not isinstance(facts, dict):
        return False
    api_list = facts.get("active_ingredients") or []
    if not isinstance(api_list, list) or not api_list:
        return False
    # If we have an API, dataset lookup is useful as brand examples.
    return True


# -----------------------------
# Main handler (progress + status)
# -----------------------------
def analyze(
    image,
    typed_name: str,
    input_mode: str,
    language: str,
    model: str,
    show_advanced: bool,
    progress=gr.Progress(track_tqdm=False),
):
    progress(0.02, desc="Starting...")
    db = load_db()

    # Evidence
    ocr_items: List[Tuple[str, float]] = []
    if input_mode == "Upload Image (OCR)":
        if image is None:
            return ("Upload an image first.", "", "", "", "", "", "", "Upload an image and click Analyze.")
        pil_img = Image.fromarray(image.astype("uint8")) if isinstance(image, np.ndarray) else image
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.open(pil_img)

        progress(0.15, desc="Reading text from image (OCR)...")
        try:
            ocr_items = run_ocr(pil_img)
        except Exception as e:
            return (f"### OCR error\n{e}", "", "", "", "", "", "", "OCR failed. Try typed mode.")
        evidence = ocr_join(ocr_items)
        ocr_conf = overall_confidence(ocr_items)
    else:
        progress(0.15, desc="Preparing typed input...")
        evidence = (typed_name or "").strip()
        ocr_conf = 0.0

    if not evidence.strip():
        return ("Please provide an image or type a medicine name.", "", "", "", "", "", "", "No input provided.")

    # Packaging checks (deterministic)
    progress(0.32, desc="Checking expiry, batch and strength...")
    pack = parse_pack_fields(evidence)
    expiry_status, batch_status, strength_status = packaging_status(
        pack.get("expiry_guess", ""),
        pack.get("batch_guess", ""),
        pack.get("strength_guess", ""),
    )

    # Confidence
    field_hits = sum(1 for k in ["strength_guess", "expiry_guess", "batch_guess"] if (pack.get(k) or "").strip())
    if input_mode == "Type Medicine Name":
        confidence_label = "Medium (typed input)"
    else:
        if ocr_conf >= 0.55 and field_hits >= 2:
            confidence_label = "High"
        elif ocr_conf >= 0.40:
            confidence_label = "Medium"
        else:
            confidence_label = "Low (retake photo recommended)"

    # LLM extraction + patient sections (primary)
    progress(0.52, desc="Extracting medicine information (AI)...")
    llm_error = ""
    facts: Dict[str, object] = {}
    sections: Dict[str, str] = {}
    try:
        facts = groq_extract_facts(input_text=evidence, preferred_language=language, model=model)
        progress(0.72, desc="Generating guidance and alternatives (AI)...")
        sections = groq_patient_sections(
            facts=facts,
            expiry_status=expiry_status,
            batch_status=batch_status,
            strength_status=strength_status,
            language=language,
            model=model,
        )
    except Exception as e:
        llm_error = str(e)

    # Dataset (ONLY when needed)
    progress(0.84, desc="Looking up brand examples (dataset, if needed)...")
    ds_subs_md = "_Dataset lookup skipped._"
    if not llm_error and should_consult_dataset_for_alternatives(facts):
        api_list = facts.get("active_ingredients") or []
        api_for_ds = str(api_list[0]).strip() if isinstance(api_list, list) and api_list else ""
        strength_for_ds = str(facts.get("strength") or "").strip()
        form_for_ds = str(facts.get("dosage_form") or "").strip()

        ds_subs = dataset_substitutes(db, api_for_ds, strength_for_ds, form_for_ds, top_k=8)
        ds_subs_md = df_to_markdown_table(ds_subs)

    # Summary (no brand buttons; user asked earlier)
    one_line = (sections.get("short_summary_line") or "").strip()
    if not one_line:
        # fallback minimal line based on extracted facts
        api_list = facts.get("active_ingredients") if isinstance(facts, dict) else []
        api_txt = ", ".join(api_list) if isinstance(api_list, list) and api_list else "Active ingredient: not confirmed"
        one_line = f"{api_txt}"

    summary_md = (
        "## DawaCheck PK\n"
        f"**Confidence:** {confidence_label}\n\n"
        f"**Quick summary:** {one_line}\n\n"
        "**Packaging checks**\n"
        f"- Expiry: {expiry_status}\n"
        f"- Batch: {batch_status}\n"
        f"- Strength: {strength_status}\n"
    ).strip()

    if llm_error:
        ingredients_md = f"### AI not available\n{llm_error}\n\n_(Enable GROQ_API_KEY in Space Secrets.)_"
        safety_md = ""
        uses_md = ""
        how_md = ""
        alternatives_md = ""
        status_line = "Done (without AI). Add GROQ_API_KEY for full results."
    else:
        ingredients_md = (sections.get("ingredients_md") or "").strip() or "No ingredient information returned."
        safety_md = (sections.get("safety_md") or "").strip() or "No safety information returned."
        uses_md = (sections.get("uses_md") or "").strip() or "No uses returned."
        how_md = (sections.get("how_md") or "").strip() or "Follow the label or your pharmacist/doctor."
        alternatives_ai_md = (sections.get("alternatives_ai_md") or "").strip() or "_No AI alternatives returned._"

        alternatives_md = (
            "## AI Alternatives (Primary)\n"
            f"{alternatives_ai_md}\n\n"
            "## Dataset Brand Examples (Secondary)\n"
            f"{ds_subs_md}"
        ).strip()

        status_line = "Done. Alternatives are AI-first; dataset used only when helpful."

    advanced_md = ""
    if show_advanced:
        advanced_md = (
            "### Advanced (OCR / Input Evidence)\n"
            f"**OCR confidence (avg):** {ocr_conf:.2f}\n\n"
            "```text\n"
            f"{evidence[:3500]}\n"
            "```\n"
        )

    progress(1.0, desc="Done.")
    return summary_md, ingredients_md, safety_md, uses_md, how_md, alternatives_md, advanced_md, status_line


# -----------------------------
# UI
# -----------------------------
APP_TITLE = "DawaCheck PK"
TAGLINE = "Scan a medicine pack or type a name — get ingredients, safety checks, uses, how-to guidance, and alternatives."
DISCLAIMER_EN = (
    "Disclaimer: Educational information only. Not medical advice. Always verify with a pharmacist/doctor. "
    "Do not use expired medicines."
)

css = """
.dc-header { padding: 12px 14px; border-radius: 12px; }
.dc-card { padding: 12px 14px; border-radius: 12px; border: 1px solid rgba(125,125,125,0.25); }
.dc-small { font-size: 0.92rem; opacity: 0.9; }

/* Make tabs wrap so they don't go into the "..." overflow menu */
.gradio-container .tab-nav { flex-wrap: wrap !important; }
.gradio-container .tab-nav button { margin-bottom: 6px !important; }
"""

with gr.Blocks(title=APP_TITLE, theme=gr.themes.Soft(), css=css) as demo:
    gr.Markdown(
        f"""
<div class="dc-header dc-card">
  <h1 style="margin-bottom:6px;">{APP_TITLE}</h1>
  <div class="dc-small">{TAGLINE}</div>
  <div class="dc-small" style="margin-top:8px;">{DISCLAIMER_EN}</div>
</div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Step 1: Provide medicine info")

            input_mode = gr.Radio(
                choices=["Upload Image (OCR)", "Type Medicine Name"],
                value="Upload Image (OCR)",
                label="Input mode",
            )

            image = gr.Image(type="numpy", label="Upload medicine image (box/strip)", height=260)

            typed_name = gr.Textbox(
                label="Type medicine name (brand or generic)",
                placeholder="e.g., Augmentin, Panadol, Brufen",
            )

            gr.Markdown("### Preferences")
            language = gr.Radio(choices=LANGUAGES, value="English", label="Output language")
            model = gr.Dropdown(
                choices=[DEFAULT_GROQ_MODEL, "llama-3.1-70b-versatile"],
                value=DEFAULT_GROQ_MODEL,
                label="AI model",
            )
            show_advanced = gr.Checkbox(value=False, label="Show Advanced (OCR text)")

            run_btn = gr.Button("Analyze", variant="primary")
            status_md = gr.Markdown("Ready.", elem_classes=["dc-card"])

        with gr.Column(scale=2):
            gr.Markdown("### Step 2: Results")

            with gr.Tabs():
                with gr.Tab("Summary"):
                    out_summary = gr.Markdown()
                with gr.Tab("Ingredients"):
                    out_ingredients = gr.Markdown()
                with gr.Tab("Safety"):
                    out_safety = gr.Markdown()
                with gr.Tab("Uses"):
                    out_uses = gr.Markdown()
                with gr.Tab("How-to"):
                    out_how = gr.Markdown()
                with gr.Tab("Alternatives"):
                    out_alts = gr.Markdown()
                with gr.Tab("Advanced"):
                    out_adv = gr.Markdown()

    run_btn.click(
        fn=analyze,
        inputs=[image, typed_name, input_mode, language, model, show_advanced],
        outputs=[out_summary, out_ingredients, out_safety, out_uses, out_how, out_alts, out_adv, status_md],
        show_progress="full",
    )

    gr.Markdown(
        """
<div class="dc-small" style="margin-top:10px;">
<b>Note:</b> AI alternatives are educational. Always confirm substitutes (same active ingredient, strength, and dosage form) with a pharmacist/doctor.
</div>
        """
    )

if __name__ == "__main__":
    demo.launch(ssr_mode=False)