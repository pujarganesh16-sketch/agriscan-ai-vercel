# AgriScan AI — Vercel migration

This package migrates the existing Gradio application to a FastAPI application on Vercel while preserving the MobileNetV2/Keras model and the documented user workflows.

## Included

- Single-image plant screening with the existing 38 output labels.
- Top-five model outputs, image-quality checks, confidence/uncertainty summaries and cautious crop guidance.
- Optional Grad-CAM-style attention visualization when the saved model supports the expected MobileNetV2 layer names.
- Batch scanning (up to five compressed images in one request).
- Per-browser scan history and PDF/CSV exports.
- My Garden records, reminders and garden CSV export.
- Scan analytics and plant-care/safety guidance.
- A responsive agricultural interface; the public interface does not expose hosting diagnostics.

## Important hosting notes

- The uploaded `agriscan_model.keras` is about 9.73 MiB and the label file contains 38 classes. The model was saved with Keras 3.13.2.
- Python is pinned to 3.11.11. The project uses `tensorflow-cpu==2.19.0` rather than the larger standard TensorFlow wheel.
- Vercel's standard Python Function bundle limit is 500 MB uncompressed. TensorFlow's CPU runtime may exceed that once installed with its dependencies. This project therefore targets Vercel Large Functions (up to 5 GB, public beta) and uses the environment variable `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`. Eligibility requires Fluid Compute with Active CPU enabled. If the account/project is not eligible, use the ONNX/TFLite conversion route described below or a dedicated inference host.
- Vercel Functions are stateless between invocations. SQLite files on the function filesystem are not suitable for persistent scan history or garden records. This package uses PostgreSQL (Neon is suitable) for durable records. The app can still run image predictions when `DATABASE_URL` is not configured, but history/garden persistence will be unavailable.
- The FastAPI endpoint accepts compressed images up to 4 MB because Vercel Functions have a 4.5 MB request body limit. The browser compresses selected images before sending them.
- Prediction scores are model outputs, not measured field accuracy or calibrated disease probabilities. The app is a screening aid, not an agronomic diagnosis or pesticide prescription.

## Deploy without breaking the existing Render app

**Create a separate GitHub repository**, for example `agriscan-ai-vercel`, and upload the contents of this package to its repository root. Do not replace `app.py` on the existing `agriscan-ai` main branch yet: that repository is connected to the current Render service, and changing its entry point could trigger a Render deployment.

Then in Vercel:

1. Add a New Project and import `pujarganesh16-sketch/agriscan-ai-vercel`.
2. Set Root Directory to `./`.
3. Choose the FastAPI framework preset (or allow Vercel to detect FastAPI from `requirements.txt`).
4. Keep the Production Branch as `main`.
5. Enable Fluid Compute if prompted. Add `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` as a Production environment variable to opt the existing project into Large Functions (if eligible).
6. Add the environment variables below, then deploy.

## Environment variables

| Name | Required | Value |
|---|---|---|
| `DATABASE_URL` | Required for persistent history/garden | Neon PostgreSQL pooled connection string; keep it secret. |
| `SESSION_SECRET` | Required for signed browser sessions | Generate a long random secret, e.g. `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | Recommended for TensorFlow deployment | Set to `1` if the project is eligible for Vercel Large Functions. |
| `AGRISCAN_MODEL` | Optional | Defaults to `./agriscan_model.keras`. |
| `AGRISCAN_LABELS` | Optional | Defaults to `./class_labels.json`. |
| `AGRISCAN_IMAGE_SIZE` | Optional | Defaults to `160`. |

The database tables are created automatically on the first database-backed request. Tables use the `agriscan_` prefix so this app can share a Neon database with other projects without colliding with their tables.

## Test endpoints

- `/` — AgriScan AI public interface
- `/api/health` — model/labels/storage readiness
- `/api/classes` — 38 supported model classes
- `/api/analyze` — single image inference (multipart form)
- `/api/batch` — batch inference (multipart form)
- `/api/history` — this browser session's scan history
- `/api/garden` — personal garden records
- `/api/reminders` — personal follow-up reminders
- `/api/analytics` — summaries of recorded scans

OpenAPI docs are disabled on the public site.

## Local development

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`.

## Data migration

The uploaded files did not include the current Render SQLite database. Any existing scan history, garden entries and reminders are therefore not included in this package. Before retiring Render, export the scan history and garden CSVs from the old application if you need those records; a separate import step will be required to place them in PostgreSQL.

## If Large Functions are unavailable

Convert the `.keras` model to ONNX or TensorFlow Lite in a compatible Python/Colab environment, then replace the TensorFlow runtime with a smaller inference runtime. That requires a separate equivalence check: compare the original model's output vector and converted model's output vector on several sample images before deploying the converted artifact.
