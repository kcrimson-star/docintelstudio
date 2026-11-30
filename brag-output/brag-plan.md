# Brag Plan: DocIntel Studio

## What is this app?
DocIntel Studio is a production Document Intelligence & Extraction Agent that ingests PDFs, scanned images, and DOCX files, classifies them, extracts validated Pydantic schemas via LangGraph self-correction, and learns from human approvals via `sqlite-vec` RAG and MCP.

## The angle
A fast, rhythmic 24-second live walkthrough built specifically for tomorrow's evaluation submission: six crisp beats matching the exact demo flow—guided tour, real invoice extraction, HITL approval learning, scanned OCR + safety guardrails, contract diff + MCP playground, and verified test/F1 metrics.

## Hook (first 2-3 seconds)
An oversized pointer enters DocIntel Studio's Liquid Glass interface, clicks through the interactive tutorial bubble, and ignites the 6-stage LangGraph pipeline (`M1 Parse -> M2 Classify -> M4 RAG -> M3 Extract -> Validate -> M6 HITL`).

## Key moments (the middle)
- `01_sample_invoice.pdf` drops in, OCR scan sweeps across, `INV-2026-901` (`INR 3,540.00`, `GSTIN: 27ABCDE1234F1Z5`) lands with a 95% radial confidence ring.
- Cursor clicks **Approve & Teach M4** → button morphs to `✓ Saved to M4 RAG`, Approved count ticks `0 → 1`, and JSON/CSV/Excel/Push ERP light up.
- Split view: `02_sample_scanned_invoice.png` passes OCR (`94%`) while `05_negative_encrypted.pdf` and `06_negative_blurry_scan.png` are cleanly caught (`HTTP 422`) without crashing.
- `03_contract_v1.pdf` vs `04_contract_v2.pdf` clause diff (`30 → 45 days`) paired with live MCP tool calls (`list_schemas`, `extract_fields`) without Claude Desktop.

## Outro / punchline
Verified benchmark count-up (`21/21 Pytest Passing`, `96.0% Doc Classification`, `94.77% Golden F1` across 50 docs) landing on `python run.py` and the `DocIntel Studio` mark.

## User flow worth showing
Upload `01_sample_invoice.pdf` → Docling/OCR + LangGraph validation → HITL review & **Approve & Teach M4** → `sqlite-vec` memory updated.

## Tone
- Preset: `app-store`
- Creative direction: Fast, confident, high-contrast Linear × Apple Liquid Glass product demo
- Interpretation: Snappy velocity-matched cuts on the 120.19 BPM beat grid, clean readable holds, crisp UI sound accents, zero fluff.

## Format: landscape — 1920x1080 (30fps)
## Duration: 24 seconds

## Visual identity (from the project)
- Background: `#07080c`
- Surface: `#121520`
- Accent: `#3b82f6` (`#10b981` success, `#f59e0b` warning, `#ef4444` error)
- Text: `#f4f6fb` (muted `#9aa5b8`)
- Display font: `Inter`
- Body font: `Inter`, `JetBrains Mono`
- Strongest visual element: Liquid Glass Workbench with radial SVG confidence ring, 6-stage LangGraph rail, and spotlight cards.

## Share copy (draft)
Built DocIntel Studio: Docling OCR, LangGraph self-correction, sqlite-vec RAG learning, Contract Diff, and an MCP server—all running locally with `python run.py` (94.77% F1 across 50 golden docs, 21/21 tests passing).

## Audio direction
- Role: Energetic rhythmic bed with clean UI interaction SFX
- Music: `happy-beats-business-moves-vol-1-by-ende-dot-app.mp3` (120.19 BPM)
- Music treatment: `data-volume="0.32"`, 0.4s fade-in, 0.8s fade-out under final payoff
- Music cue guidance: Bundled preset (`happy-beats-business-moves-vol-1-by-ende-dot-app.music-cues.md`, 120.19 BPM). Major cuts aligned to beat grid at `3.52s`, `7.52s`, `11.52s`, `16.02s`, `20.51s` (strong cues at `16.02s`, `20.02s`/`20.51s`).
- Audio-reactive treatment: Subtle CSS glow presence on hero brand mark (no waveform bars).
- SFX posture: Moderate, motion-matched low-HF-risk Kenney picks (`click_003.ogg`, `drop_001.ogg`, `switch_007.ogg`, `error_005.ogg`, `impactSoft_medium_001.ogg`, `impactBell_heavy_000.ogg`).

## Storyboard

### Scene 1 — Guided Tour & Architecture — 3.52s (`0.00s → 3.52s`)
Hook headline + DocIntel Studio topbar, spotlight tutorial bubble (`Step 1 of 6 · Skip / Next`), and 6-stage LangGraph rail (`M1 Parse → M2 Classify → M4 RAG → M3 Extract → Validate → M6 HITL`). Oversized cursor glides in from below and clicks `Next`.
Sequential/interaction: 6 pipeline stages cascade in; oversized cursor clicks Tutorial `Next`.
Audio intent: Crisp launch accent + UI click.
Transition mood: `cut-the-curve LEFT` → Scene 2

### Scene 2 — Upload & Extract Real Invoice — 4.00s (`3.52s → 7.52s`)
`01_sample_invoice.pdf` lands in the dropzone, OCR scan sweep runs, and `INV-2026-901` (`Nexus Cloud Infrastructure Pvt Ltd`, `GSTIN: 27ABCDE1234F1Z5`, `Total: INR 3,540.00`) appears with `95%` radial SVG ring and GSTIN/Total/Date validation checks.
Sequential/interaction: Dropzone scan sweep → extracted field cards reveal with confidence bars.
Audio intent: Soft drop on file land + switch click on extraction complete.
Transition mood: `cut-the-curve LEFT` → Scene 3

### Scene 3 — HITL Approval & M4 Learning — 4.00s (`7.52s → 11.52s`)
Cursor clicks **Approve & Teach M4** → button morphs to `✓ Saved to M4 RAG`, Approved KPI ticks `0 → 1`, `sqlite-vec` memory badge lights up, and export/ERP pills (`JSON`, `CSV`, `Excel`, `Push ERP`) land.
Sequential/interaction: Cursor click ignites approval morph + KPI increment + export pills cascade.
Audio intent: Click on button + warm confirmation accent.
Transition mood: `cut-the-curve LEFT` → Scene 4

### Scene 4 — Scanned OCR + Negative Safety Guardrails — 4.50s (`11.52s → 16.02s`)
Left card: `02_sample_scanned_invoice.png` extracted cleanly (`INV-SCAN-302 · 94%`). Right card: `05_negative_encrypted.pdf` (`HTTP 422 · Password-Protected`) and `06_negative_blurry_scan.png` (`HTTP 422 · Too Blurry`) caught cleanly with zero crash.
Sequential/interaction: Left OCR result settles, then two guardrail cards snap in.
Audio intent: Drop on OCR pass, short `error_005.ogg` accent on 422 guardrail catch.
Transition mood: `cut-the-curve LEFT` → Scene 5

### Scene 5 — Contract Clause Diff + MCP Playground — 4.49s (`16.02s → 20.51s`)
Left: `03_contract_v1.pdf` vs `04_contract_v2.pdf` clause diff (`MODIFIED: 30→45 days`, `REMOVED: Confidentiality`, `ADDED: Liability Cap`). Right: Built-in **MCP Tools** executing `list_schemas` & `extract_fields` (no Claude Desktop needed).
Sequential/interaction: 3 diff cards appear sequentially + MCP JSON response populates.
Audio intent: Beat-aligned card reveals + click on MCP invoke.
Transition mood: `inverse zoom-through` → Scene 6

### Scene 6 — Verified Metrics & Launch Payoff — 3.49s (`20.51s → 24.00s`)
Three bold verified metric cards (`21 / 21 Pytest Passing`, `96.0% Classification`, `94.77% Golden F1`) + `python run.py` command badge + `DocIntel Studio` final lockup.
Sequential/interaction: 3 metric cards land in cascade, followed by `python run.py` pill.
Audio intent: Resonant bell (`impactBell_heavy_000.ogg`) on final payoff + music fade-out.
