"""
Document Intelligence — AI-Powered Document Classification & Extraction
Flask backend powered by Gemini Flash.
"""

import os
import sys
import json
import traceback
from pathlib import Path
from flask import Flask, request, jsonify, render_template

import google.generativeai as genai

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Gemini setup — check env, then fall back to .env files
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    # Walk up from this file to find a .env with GEMINI_API_KEY
    for ancestor in Path(__file__).resolve().parents:
        env_file = ancestor / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
                    GEMINI_API_KEY = line.split("=", 1)[1].strip().strip("\"'")
                    break
        if GEMINI_API_KEY:
            break

if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not found.")
    print("Set it via environment variable or add it to a .env file.")
    sys.exit(1)

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

# ---------------------------------------------------------------------------
# Allowed extensions
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB

MIME_MAP = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
}

# ---------------------------------------------------------------------------
# System prompt for Gemini
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert document analyst for a professional services firm.
Analyze the uploaded document and return a JSON object with EXACTLY this structure — no markdown fences, no extra text, just valid JSON:

{
  "type": "<document type>",
  "confidence": <integer 0-100>,
  "fields": [
    {"label": "<field name>", "value": "<extracted value>"}
  ],
  "flags": ["<issue description>"],
  "summary": "<1-2 sentence summary of what this document is and its key details>"
}

DOCUMENT TYPE must be one of:
W-2, 1099-NEC, 1099-MISC, 1099-INT, Bank Statement, Invoice, Receipt, Tax Return, P&L, Balance Sheet, Engagement Letter, ID/Passport, Utility Bill, Other

EXTRACTION RULES:
- For tax forms (W-2, 1099-*): extract employer/payer name, recipient name, tax year, total compensation/income amounts, EIN (mask middle digits like XX-XXX1234), SSN (mask as ***-**-1234), addresses
- For bank statements: extract bank name, account holder, statement period, beginning/ending balance, total deposits, total withdrawals
- For invoices: extract vendor name, invoice number, date, due date, line items with amounts, subtotal, tax, total
- For receipts: extract merchant name, date, items with prices, subtotal, tax, total, payment method
- For tax returns: extract filer name, tax year, filing status, AGI, total tax, refund/amount owed
- For P&L / Balance Sheet: extract company name, period, key line items (revenue, expenses, net income / total assets, liabilities, equity)
- For engagement letters: extract firm name, client name, engagement type, fee structure, effective date
- For ID/Passport: extract name, document number (mask middle digits), nationality, date of birth, expiration date
- For utility bills: extract provider, account holder, service address, billing period, amount due, due date
- For Other: extract whatever key fields are present

FLAGS — add any of these that apply:
- "Image is blurry or low quality" — if text is hard to read
- "Document appears incomplete" — if pages seem missing or content is cut off
- "Document is unsigned" — if a signature line exists but is empty
- "Sensitive information visible" — if unmasked SSN/account numbers are fully legible
- "Poor scan quality" — if the scan is skewed, dark, or has artifacts
- "Multiple document types detected" — if the upload contains more than one document type

CONFIDENCE scoring:
- 90-100: Clear document, high certainty on type and all fields
- 70-89: Readable but some fields uncertain or partially obscured
- 50-69: Poor quality or unusual format, several fields uncertain
- Below 50: Very unclear, best guess only

Always mask sensitive numbers (SSN, full account numbers). Never return raw sensitive data.
Return ONLY the JSON object. No explanation, no markdown code fences."""


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_document():
    """Accept a file upload, send to Gemini Flash, return structured JSON."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided. Please upload a document."}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected. Please choose a document."}), 400

        if not allowed_file(file.filename):
            return jsonify({
                "error": f"Unsupported file type. Accepted formats: {', '.join(ALLOWED_EXTENSIONS).upper()}"
            }), 400

        # Read file bytes
        file_bytes = file.read()
        if len(file_bytes) == 0:
            return jsonify({"error": "The uploaded file is empty."}), 400
        if len(file_bytes) > MAX_FILE_SIZE:
            return jsonify({"error": "File too large. Maximum size is 20 MB."}), 400

        # Determine MIME type
        ext = file.filename.rsplit(".", 1)[1].lower()
        mime_type = MIME_MAP.get(ext, "application/octet-stream")

        # Build Gemini request
        contents = [
            SYSTEM_PROMPT,
            {
                "mime_type": mime_type,
                "data": file_bytes,
            },
        ]

        # Call Gemini Flash
        response = model.generate_content(contents)
        raw_text = response.text.strip()

        # Strip markdown fences if Gemini wraps them anyway
        if raw_text.startswith("```"):
            # Remove opening fence (```json or ```)
            raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3].strip()

        # Parse JSON
        try:
            result = json.loads(raw_text)
        except json.JSONDecodeError:
            # Attempt to extract JSON from response
            start = raw_text.find("{")
            end = raw_text.rfind("}") + 1
            if start != -1 and end > start:
                result = json.loads(raw_text[start:end])
            else:
                return jsonify({
                    "error": "Failed to parse AI response. Please try again.",
                    "raw": raw_text[:500],
                }), 500

        # Validate expected keys
        for key in ("type", "confidence", "fields", "summary"):
            if key not in result:
                result[key] = {"type": "Other", "confidence": 0, "fields": [], "summary": "Analysis incomplete."}.get(key)
        if "flags" not in result:
            result["flags"] = []

        # Clamp confidence
        result["confidence"] = max(0, min(100, int(result.get("confidence", 0))))

        # Attach original filename
        result["filename"] = file.filename

        return jsonify(result)

    except json.JSONDecodeError:
        return jsonify({"error": "AI returned an invalid response. Please try again."}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n  Document Intelligence Server")
    print("  ----------------------------")
    print("  http://localhost:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=True)
