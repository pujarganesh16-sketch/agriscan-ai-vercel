# AgriScan AI — Enhanced Plant Health Workspace

This release upgrades the AgriScan AI user experience while preserving the existing FastAPI application, 38-class Keras model, API routes, and Vercel deployment configuration.

## What's improved

### Screening interface
- Cleaner, responsive workspace with a persistent navigation sidebar, clear section hierarchy, mobile navigation, and accessible focus states.
- Faster-feeling photo workflow with browser-side image resizing, drag-and-drop upload, preview/remove controls, and a clear analysis progress state.
- Batch scanning workflow for up to five photos, with CSV export.

### More organised analysis output
- Eight ranked model outputs (previously five) from the existing 38-class model.
- Clear display of the leading class, model score, healthy-class score, top-two score margin, and normalised model-output entropy.
- A visual score ring and ranked comparison bars.
- More detailed photo diagnostics: dimensions, brightness, contrast, edge-strength sharpness indicator, green-pixel heuristic, grayscale entropy, average RGB channels, mean saturation, dark-pixel fraction, and highlight-pixel fraction.
- Optional Grad-CAM-style attention overlay remains available when the saved model supports the required layer names.
- Structured, rule-based next-step cards retain the existing cautious plant-care guidance.

### Reports and records
- Download a detailed, print-ready HTML screening report that can be opened in a browser and saved as PDF.
- Export the raw screening response as JSON and copy a text summary.
- Existing server-generated PDF remains available for scans saved to PostgreSQL.
- If connected database storage is unavailable, scan history, garden records, and reminders can fall back to browser-local storage on that device. Local records are not synced to other browsers or devices.
- Field-insight charts can summarise either connected records or browser-local records.

## Scientific and product limitations

- The classifier itself has not been retrained or made more accurate by this UI update. It remains the same 38-class model.
- The displayed model score is the model's output for a class; it is not a calibrated probability of disease and is not measured field accuracy.
- The top-two margin and normalised entropy describe the model-output distribution, not diagnostic certainty.
- RGB averages, saturation, brightness, dark/highlight fractions, green-pixel fraction, contrast, sharpness and entropy are image heuristics. They are not leaf segmentation, disease severity, nutrient status, or laboratory measurements.
- The attention overlay is a visual inspection aid, not a disease boundary or proof of model reasoning.
- Do not apply pesticides, remove plants, or make high-impact agronomic decisions solely from the model output. Confirm important findings with qualified local agricultural expertise and current local guidance.

## Deploying the update to the existing Vercel project

The safest update to the currently deployed GitHub repository is to replace **only these two root-level files**:

1. `app.py`
2. `index.html`

Keep these existing files and settings unchanged:
- `pyproject.toml`
- `vercel.json`
- `agriscan_model.keras`
- `class_labels.json`
- Vercel environment variables, including `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`

Do not upload this ZIP as a single file and expect GitHub to extract it. Extract it on your computer first, then upload the two replacement files to the repository root and commit them to `main`. Vercel should create a new deployment from that commit.

This package intentionally does not contain `requirements.txt`; the current Vercel deployment resolves Python dependencies from `pyproject.toml`.

## Environment variables

The existing deployment may use:
- `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` for the TensorFlow function bundle, subject to Vercel project eligibility.
- `DATABASE_URL` for PostgreSQL-backed records.
- `SESSION_SECRET` for signed browser sessions.

Do not disclose database URLs or session secrets in public commits or screenshots.

## Verification checklist

1. Confirm Vercel builds the new Git commit and shows **Ready**.
2. Open `/api/health` and check that the model and 38-class label files are present. This endpoint checks file readiness; actual inference must still be tested.
3. Upload a real leaf photograph and confirm the model returns ranked outputs.
4. Try the attention overlay, detailed report download, JSON export, and batch CSV.
5. Test history, garden, and reminders. Confirm whether they are database-backed or browser-local in the current environment.
6. Keep the previous deployment and Render deployment available for rollback until all workflows are verified.
