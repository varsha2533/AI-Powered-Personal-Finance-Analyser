"""
Natural-language explanations for the XGB V7 anomaly model using Gemini.

- Reads API key/model from environment or .env:
    GEMINI_API_KEY or GOOGLE_API_KEY  -> API key
    GEMINI_MODEL_NAME or GOOGLE_AI_MODEL -> model name

- Main entrypoint:
    generate_nlp_explanation(shap_explanation, transaction_context, language, detail_level)

The shap_explanation dict may optionally contain:
    - rule_based: { rule_is_anomaly, rule_score, rule_flags }
    - final_is_anomaly: bool
These are used to align the text with the hybrid (model + simple checks) decision.
"""

import os
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
import google.generativeai as genai

# ============================================================
# 1. Load environment + configure Gemini
# ============================================================

# Load from .env (project root)
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY / GOOGLE_API_KEY not found. "
        "Please set it in your environment or .env file."
    )

MODEL_NAME = (
    os.getenv("GEMINI_MODEL_NAME")
    or os.getenv("GOOGLE_AI_MODEL")
    or "gemini-2.5-flash"
)

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(MODEL_NAME)

print(f"[NLP] Using Gemini model: {MODEL_NAME}")


# ============================================================
# 2. Prompt builder
# ============================================================

def _humanise_rule_flags(rule_flags: List[str]) -> str:
    """
    Turn internal rule flags into short natural phrases to show in the prompt.
    """
    mapped = []
    for f in rule_flags:
        if f == "HIGH_CATEGORY_P99":
            mapped.append("the amount is extremely high for this category")
        elif f == "HIGH_CATEGORY_P95":
            mapped.append("the amount is higher than typical for this category")
        elif f == "HIGH_VALUE_AT_NIGHT":
            mapped.append("this is a high-value transaction made late at night or very early morning")
        elif f == "ESSENTIAL_NIGHT_SPEND":
            mapped.append("an essential expense (like groceries, healthcare, or utilities) happened at an unusual time")
        elif f == "ESSENTIAL_HIGH_VALUE":
            mapped.append("an essential expense is unusually large")
        else:
            mapped.append(f.lower().replace("_", " "))
    if not mapped:
        return "no additional simple checks were triggered."
    return "; ".join(mapped)


def build_prompt(
    shap_explanation: Dict[str, Any],
    txn_context: Dict[str, Any],
    language: str = "en",
    detail_level: str = "medium",
) -> str:
    """
    Build a prompt for Gemini using SHAP outputs + transaction context + (optional) rule-based info.

    detail_level: 'short' | 'medium' | 'long'
    """

    # Core model outputs
    pred_proba = float(shap_explanation.get("pred_proba", 0.5))
    raw_pred_label = int(shap_explanation.get("pred_label", 0))

    # Rule-based info (optional)
    rule_info: Dict[str, Any] = shap_explanation.get("rule_based") or {}
    rule_is_anomaly = bool(rule_info.get("rule_is_anomaly", False))
    rule_flags: List[str] = list(rule_info.get("rule_flags", []))

    # Final decision: prefer explicit final_is_anomaly, else (model OR rules)
    final_is_anomaly = bool(
        shap_explanation.get("final_is_anomaly", raw_pred_label == 1 or rule_is_anomaly)
    )

    threshold = float(shap_explanation.get("threshold", 0.80))

    top_pos: List = shap_explanation.get("top_positive", [])
    top_neg: List = shap_explanation.get("top_negative", [])

    # Basic transaction info if present
    amount = txn_context.get("amount")
    category = txn_context.get("category") or txn_context.get("category_name")
    timestamp = txn_context.get("timestamp")

    # Style instruction based on detail_level
    if detail_level == "short":
        style_instr = (
            "Write a very concise explanation (2–3 sentences max), "
            "suitable for showing in a small UI tooltip."
        )
    elif detail_level == "long":
        style_instr = (
            "Write a detailed but clear explanation (2–4 short paragraphs), "
            "suitable for an analyst reviewing the transaction."
        )
    else:  # medium (default)
        style_instr = (
            "Write a clear, user-friendly explanation in 4–6 sentences, "
            "suitable for a banking app user."
        )

    # Decision text (aligned with hybrid decision)
    if final_is_anomaly:
        decision_text = (
            "The system currently treats this as a *suspicious / unusual* transaction."
        )
    else:
        decision_text = (
            "The system currently treats this as a *normal / expected* transaction."
        )

    # Format SHAP reasons into bullet-like text
    def fmt_reasons(pairs, sign="+"):
        lines = []
        for feat, value in pairs:
            try:
                val = float(value)
            except Exception:
                val = 0.0
            lines.append(f"- {feat} (SHAP contribution {sign}{val:.3f})")
        return "\n".join(lines) if lines else "- (no strong factors found)"

    pos_text = fmt_reasons(top_pos, "+")
    neg_text = fmt_reasons(top_neg, "")

    # Humanised extra cues from simple checks
    rule_summary = _humanise_rule_flags(rule_flags)

    prompt = f"""
You are an AI assistant that explains anomaly detection decisions for a personal finance app.
The underlying core model is an XGBoost-based anomaly detector, and its output is combined with
a few simple checks based on amount, category and time of day.

Your job is to explain **why** a transaction was treated as suspicious or normal, in **simple and reassuring language**.

The app is for users in India. All amounts are in **Indian Rupees (INR)** and should be
written with the **₹ symbol**, for example: "₹4,999" and **never** "$4999".

User-facing language: {language}
{style_instr}

System decision (hybrid of model + simple checks):
- Predicted anomaly probability from the model: {pred_proba:.6f}
- Decision threshold used by the model: {threshold:.2f}
- Final combined decision: {decision_text}

Transaction context (if available):
- Amount: {amount} INR (Indian Rupees, symbol: ₹)
- Category: {category}
- Timestamp: {timestamp}

Feature-based SHAP explanation (higher absolute value = more influence):

Main factors pushing TOWARDS "anomaly":
{pos_text}

Main factors pushing TOWARDS "normal":
{neg_text}

Additional signals from quick sanity checks (amount, category, time-of-day):
- {rule_summary}

Instructions for your explanation:
1. Start by clearly stating whether the transaction looks unusual or normal **according to the final combined decision** above, and mention confidence qualitatively (e.g., 'quite confident').
2. When it is considered suspicious, emphasise both:
   a) model-related reasons (e.g., much higher than the user's usual pattern, or different from the category's norm), and
   b) any strong extra signals from the quick checks (for example, large amounts late at night or unusually large essential expenses).
3. When it is considered normal, you can still briefly acknowledge any high amount or odd timing, but explain why the overall pattern still fits the user's behaviour.
4. Do **not** mention SHAP scores, thresholds, or internal variable names directly; describe the ideas in plain language.
5. Keep the tone neutral and helpful, not alarming. Use phrases like "appears unusual compared to your past spending" rather than "this is definitely fraud".
6. End with a short note like: "If you don't recognize this transaction, you can review it or contact support."
7. Always use Indian Rupees formatting with the ₹ symbol, like "₹4,999", and never use the '$' symbol.

Now, write the final explanation text only.
"""
    return prompt


# ============================================================
# 3. Public API: generate_nlp_explanation
# ============================================================

def generate_nlp_explanation(
    shap_explanation: Dict[str, Any],
    transaction_context: Optional[Dict[str, Any]] = None,
    language: str = "en",
    detail_level: str = "medium",
) -> str:
    """
    Generate a natural language explanation based on SHAP outputs and transaction context.

    Parameters
    ----------
    shap_explanation : dict
        SHAP results plus optional 'rule_based' and 'final_is_anomaly' info.
    transaction_context : dict
        Raw transaction context (amount, category, timestamp, etc.).
    language : str
        e.g. 'en'.
    detail_level : str
        'short', 'medium', or 'long' – controls verbosity.
    """
    txn_context = transaction_context or {}

    prompt = build_prompt(
        shap_explanation=shap_explanation,
        txn_context=txn_context,
        language=language,
        detail_level=detail_level,
    )

    try:
        response = model.generate_content(prompt)
        text = getattr(response, "text", None)
        if text is None:
            text = str(response)
        return text.strip()

    except Exception as e:
        print(f"[NLP] Gemini call failed: {e!r} — returning fallback explanation.")

        rule_info: Dict[str, Any] = shap_explanation.get("rule_based") or {}
        rule_is_anomaly = bool(rule_info.get("rule_is_anomaly", False))
        final_is_anomaly = bool(
            shap_explanation.get(
                "final_is_anomaly",
                (shap_explanation.get("pred_label", 0) == 1) or rule_is_anomaly,
            )
        )

        label_str = (
            "an anomalous / unusual transaction"
            if final_is_anomaly
            else "a normal transaction"
        )
        return (
            "This transaction was evaluated by the anomaly detection system as "
            f"{label_str}. The decision was driven by a mix of factors such as the "
            "transaction amount, how it compares to your typical spending and to "
            "the usual amounts in this category, as well as recent patterns in your "
            "transactions (frequency, timing, and gaps). Some quick checks based on "
            "amount, category, and time-of-day were also taken into account. "
            "Because of an internal issue, a more detailed natural-language explanation "
            "could not be generated automatically, but the system has still used these "
            "signals consistently with your historical data to score the transaction."
        )