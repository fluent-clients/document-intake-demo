# Document Intelligence — AI-Powered Intake Demo

Upload any document (PDF, PNG, JPG) and get instant AI classification + field extraction.

## Setup (30 seconds)

```bash
git clone https://github.com/fluent-clients/document-intake-demo.git
cd document-intake-demo
pip install flask google-generativeai
```

## Run

```bash
# Set your Gemini API key
export GEMINI_API_KEY="your-key-here"

# Windows (PowerShell)
$env:GEMINI_API_KEY="your-key-here"

# Start
python server.py
```

Open **http://localhost:5050** — drag and drop any document.

## What It Does

1. Upload a PDF, image, or scan
2. AI classifies the document type (W-2, 1099, invoice, bank statement, etc.)
3. Extracts key fields (names, dates, amounts, masked SSN/EIN)
4. Flags issues (blurry, incomplete, unsigned)
5. Returns a structured summary — all in real time

## Supported Document Types

W-2, 1099-NEC, 1099-MISC, 1099-INT, Bank Statement, Invoice, Receipt, Tax Return, P&L, Balance Sheet, Engagement Letter, ID/Passport, Utility Bill

---

Built by Fluent AI
