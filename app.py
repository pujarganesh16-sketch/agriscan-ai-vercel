from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import threading
import uuid
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("AGRISCAN_MODEL", str(APP_DIR / "agriscan_model.keras")))
LABELS_PATH = Path(os.getenv("AGRISCAN_LABELS", str(APP_DIR / "class_labels.json")))
INDEX_PATH = APP_DIR / "index.html"
IMAGE_SIZE = int(os.getenv("AGRISCAN_IMAGE_SIZE", "160"))
MAX_UPLOAD_BYTES = 4_000_000
MAX_BATCH_FILES = 5
MAX_BATCH_TOTAL_BYTES = 4_000_000
SESSION_COOKIE = "agriscan_session"
SESSION_SECRET = os.getenv("SESSION_SECRET", "")
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
LOGGER = logging.getLogger("agriscan")

app = FastAPI(title="AgriScan AI", docs_url=None, redoc_url=None, openapi_url=None)
_MODEL = None
_CLASS_NAMES: list[str] | None = None
_MODEL_LOCK = threading.Lock()
_DB_READY = False
_DB_LOCK = threading.Lock()


def _labels() -> list[str]:
    global _CLASS_NAMES
    if _CLASS_NAMES is None:
        if not LABELS_PATH.is_file():
            raise RuntimeError("The plant classification label file is missing.")
        loaded = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or len(loaded) != 38:
            raise RuntimeError("The class-label file must contain the expected 38 labels.")
        _CLASS_NAMES = [str(item) for item in loaded]
    return _CLASS_NAMES


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        if not MODEL_PATH.is_file():
            raise RuntimeError("The trained plant-health model is missing from the deployment.")
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            import tensorflow as tf
            try:
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:
                pass
        except Exception as exc:
            raise RuntimeError("The image-analysis runtime could not be loaded. Please try again later.") from exc
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        labels = _labels()
        output_classes = int(model.output_shape[-1])
        if output_classes != len(labels):
            raise RuntimeError(f"Model has {output_classes} outputs but {len(labels)} labels were supplied.")
        _MODEL = model
        return _MODEL


def pretty_label(label: str) -> str:
    return str(label).replace("___", " — ").replace("_", " ").strip()


def _safe_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Please upload an image smaller than 4 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if image.width < 120 or image.height < 120:
            raise HTTPException(status_code=422, detail="Use a clearer image with at least 120 pixels on each side.")
        if image.width * image.height > 25_000_000:
            raise HTTPException(status_code=413, detail="The image dimensions are too large. Resize it and try again.")
        return image
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=415, detail="This file is not a supported image. Please use JPEG, PNG or WebP.") from exc


def image_quality_report(image: Image.Image) -> dict[str, Any]:
    img = image.convert("RGB")
    thumb = img.copy()
    thumb.thumbnail((512, 512))
    gray_img = thumb.convert("L")
    stat = ImageStat.Stat(gray_img)
    edge_mean = float(np.asarray(gray_img.filter(ImageFilter.FIND_EDGES), dtype=np.float32).mean())
    arr = np.asarray(thumb, dtype=np.uint8)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green_fraction = float(((g > r * 1.04) & (g > b * 0.96) & (g > 40)).mean())
    brightness_arr = np.asarray(gray_img, dtype=np.float32)
    brightness = float(brightness_arr.mean())
    contrast = float(stat.stddev[0])
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.uint8)
    saturation_mean = float(hsv[:, :, 1].astype(np.float32).mean())
    hist = np.asarray(gray_img.histogram(), dtype=np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    return {
        "width": img.width,
        "height": img.height,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness_indicator": round(edge_mean, 2),
        "green_fraction": round(green_fraction, 4),
        "grayscale_entropy_bits": round(entropy, 3),
        "mean_red": round(float(r.mean()), 1),
        "mean_green": round(float(g.mean()), 1),
        "mean_blue": round(float(b.mean()), 1),
        "mean_saturation": round(saturation_mean, 1),
        "dark_pixel_fraction": round(float((brightness_arr < 40).mean()), 4),
        "highlight_pixel_fraction": round(float((brightness_arr > 225).mean()), 4),
        "note": "These are image-quality and colour heuristics, not proof that the image contains a leaf or measures disease severity.",
    }


def image_precheck(image: Image.Image) -> tuple[bool, str, str]:
    img = image.convert("RGB")
    thumb = img.resize((128, 128))
    arr = np.asarray(thumb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green_ratio = float(((g > r * 1.04) & (g > b * 0.96) & (g > 40)).mean())
    gray_img = img.convert("L").resize((128, 128))
    contrast = float(ImageStat.Stat(gray_img).stddev[0])
    edge_strength = float(np.asarray(gray_img.filter(ImageFilter.FIND_EDGES), dtype=np.float32).mean())
    if min(img.size) < 120:
        return False, "Image resolution is too small.", "Upload a larger, clearer leaf photograph."
    if contrast < 10 or edge_strength < 1.8:
        return False, "The photo appears blurry, too dark or low-contrast.", "Use natural light, hold the camera steady and keep the leaf in focus."
    if green_ratio < 0.025:
        return False, "Leaf context is uncertain.", "Upload a close-up photograph of a plant leaf. This quick check cannot identify objects."
    if green_ratio < 0.08:
        return True, "Basic image check passed; leaf context remains uncertain.", "The image passed basic quality checks, but this does not confirm that it is a leaf."
    return True, "Basic photo check passed.", "The photo-quality check is heuristic, not a trained leaf detector."


def _preprocess(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32)
    # Equivalent to tf.keras.applications.mobilenet_v2.preprocess_input for RGB [0,255].
    arr = arr / 127.5 - 1.0
    return np.expand_dims(arr, axis=0)


def guidance_for(label: str) -> dict[str, str]:
    low = label.lower()
    if "healthy" in low:
        return {
            "summary": "Likely healthy class",
            "organic": "Continue observation and maintain healthy soil using crop-appropriate compost or organic matter.",
            "chemical": "This prediction alone does not indicate a need for chemical treatment. Avoid unnecessary spraying.",
            "prevention": "Water at soil level where practical, provide airflow, clean tools and inspect new growth weekly.",
            "urgency": "Routine monitoring",
        }
    if "late blight" in low:
        return {
            "summary": "Possible late-blight pattern",
            "organic": "Inspect several plants. Where local guidance recommends it, remove heavily affected material and dispose of it safely; do not compost suspected infected tissue.",
            "chemical": "Confirm the disease and check current local crop guidance before using any product. Only use products registered for this crop and disease, strictly according to the label.",
            "prevention": "Reduce leaf wetness, avoid overhead irrigation where practical, improve spacing and airflow, and inspect after cool or wet weather.",
            "urgency": "Prompt local confirmation recommended",
        }
    if "powdery mildew" in low:
        return {
            "summary": "Possible powdery-mildew pattern",
            "organic": "Improve airflow and remove affected material only when appropriate for the crop and local advice.",
            "chemical": "If confirmed, ask an agricultural extension officer about locally registered, crop-approved options. Follow the product label.",
            "prevention": "Avoid overcrowding, monitor new growth, and use crop-appropriate watering and sanitation.",
            "urgency": "Confirm before treatment",
        }
    if "bacterial" in low:
        return {
            "summary": "Possible bacterial-disease pattern",
            "organic": "Clean tools between plants and remove affected material only where recommended by local crop guidance.",
            "chemical": "Many fungicides do not cure established bacterial disease. Confirm the cause before selecting a product; use only registered products as labelled.",
            "prevention": "Reduce leaf wetness, avoid handling wet plants, clean tools and consider crop rotation where appropriate.",
            "urgency": "Confirm before treatment",
        }
    if "mosaic" in low or "yellow leaf curl" in low or "virus" in low:
        return {
            "summary": "Possible viral-symptom pattern",
            "organic": "Check nearby plants and insect activity. Ask a local extension officer before removing plants or applying treatments.",
            "chemical": "There is no general chemical cure for an established plant virus. Do not apply pesticides based on this image alone.",
            "prevention": "Use healthy planting material, monitor insect vectors, sanitize tools and follow crop-specific local guidance.",
            "urgency": "Prompt confirmation recommended",
        }
    return {
        "summary": "Possible disease pattern",
        "organic": "Compare symptoms on several leaves with a trusted local crop guide before taking action.",
        "chemical": "Do not select a pesticide from this prediction alone. Confirm the disease and use only products registered for the crop and region, according to the label.",
        "prevention": "Provide good airflow, avoid unnecessary leaf wetness, clean tools and inspect nearby plants.",
        "urgency": "Uncertain — confirm locally",
    }


def _uncertainty(probabilities: np.ndarray) -> dict[str, float]:
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total <= 0:
        values = np.full(values.size, 1.0 / max(values.size, 1))
    else:
        values = values / total
    ordered = np.sort(values)[::-1]
    positive = values[values > 0]
    entropy = float(-(positive * np.log2(positive)).sum()) if positive.size else 0.0
    normalized_entropy = entropy / np.log2(values.size) if values.size > 1 else 0.0
    margin = float(ordered[0] - ordered[1]) if ordered.size > 1 else float(ordered[0])
    return {"top_two_margin": round(margin, 5), "normalized_entropy": round(float(normalized_entropy), 5)}


def _gradcam(image: Image.Image, class_index: int) -> str | None:
    try:
        import tensorflow as tf
        model = _load_model()
        base = model.get_layer("mobilenetv2_1.00_160")
        last_conv = base.get_layer("out_relu")
        grad_model = tf.keras.Model(model.inputs, [last_conv.output, model.output])
        batch = tf.convert_to_tensor(_preprocess(image))
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(batch, training=False)
            loss = preds[:, class_index]
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(weights[:, None, None, :] * conv_outputs, axis=-1)[0]
        cam = tf.maximum(cam, 0)
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        heat = np.asarray(tf.image.resize(cam[..., None], image.size[::-1]).numpy().squeeze())
        heat = np.uint8(255 * heat)
        heat_rgb = np.zeros((heat.shape[0], heat.shape[1], 3), dtype=np.uint8)
        heat_rgb[:, :, 0] = heat
        heat_rgb[:, :, 1] = np.clip(heat.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
        overlay = Image.blend(image.convert("RGB").resize((heat.shape[1], heat.shape[0])), Image.fromarray(heat_rgb), 0.38)
        buffer = io.BytesIO()
        overlay.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        LOGGER.exception("Grad-CAM could not be generated for this model.")
        return None


def _db_connect():
    if not DATABASE_URL:
        raise RuntimeError("Persistent storage is not configured. Add DATABASE_URL in the hosting environment.")
    try:
        import psycopg
        return psycopg.connect(DATABASE_URL, connect_timeout=8)
    except Exception as exc:
        raise RuntimeError("Persistent storage is temporarily unavailable.") from exc


def _ensure_db():
    global _DB_READY
    if _DB_READY:
        return
    if not DATABASE_URL:
        return
    with _DB_LOCK:
        if _DB_READY:
            return
        with _db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS agriscan_scans (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL,
                        plant_name TEXT NOT NULL DEFAULT '',
                        original_filename TEXT NOT NULL DEFAULT '',
                        prediction TEXT NOT NULL,
                        confidence DOUBLE PRECISION NOT NULL,
                        healthy_probability DOUBLE PRECISION NOT NULL,
                        risk_level TEXT NOT NULL,
                        predictions JSONB NOT NULL,
                        quality_note TEXT NOT NULL,
                        quality_metrics JSONB NOT NULL
                    )
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS agriscan_scans_session_created_idx ON agriscan_scans(session_id, created_at DESC)")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS agriscan_garden (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        plant_name TEXT NOT NULL,
                        crop_type TEXT NOT NULL,
                        location_note TEXT NOT NULL DEFAULT '',
                        notes TEXT NOT NULL DEFAULT '',
                        created_at TIMESTAMPTZ NOT NULL,
                        last_scan_id BIGINT
                    )
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS agriscan_garden_session_idx ON agriscan_garden(session_id, id DESC)")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS agriscan_reminders (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        garden_id BIGINT NOT NULL REFERENCES agriscan_garden(id) ON DELETE CASCADE,
                        reminder_date DATE NOT NULL,
                        message TEXT NOT NULL,
                        completed BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL
                    )
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS agriscan_reminders_session_idx ON agriscan_reminders(session_id, reminder_date)")
        _DB_READY = True


def _session_signature(session_id: str) -> str:
    secret = SESSION_SECRET or "local-development-only-change-this"
    return hmac.new(secret.encode("utf-8"), session_id.encode("utf-8"), hashlib.sha256).hexdigest()


def _read_session(value: str | None) -> str | None:
    if not value or "." not in value:
        return None
    session_id, signature = value.rsplit(".", 1)
    try:
        uuid.UUID(session_id)
    except ValueError:
        return None
    return session_id if hmac.compare_digest(signature, _session_signature(session_id)) else None


@app.middleware("http")
async def session_middleware(request: Request, call_next):
    token = request.cookies.get(SESSION_COOKIE)
    session_id = _read_session(token)
    is_new = session_id is None
    if is_new:
        session_id = str(uuid.uuid4())
    request.state.session_id = session_id
    response = await call_next(request)
    if is_new:
        response.set_cookie(
            SESSION_COOKIE,
            f"{session_id}.{_session_signature(session_id)}",
            max_age=60 * 60 * 24 * 365,
            httponly=True,
            secure=(request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"),
            samesite="lax",
            path="/",
        )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    return response


def _require_db():
    if not SESSION_SECRET:
        raise HTTPException(status_code=503, detail="Secure personal sessions are not configured yet.")
    if not DATABASE_URL:
        raise HTTPException(status_code=503, detail="Your personal garden and scan history need persistent storage. Please try again later.")
    try:
        _ensure_db()
    except Exception:
        LOGGER.exception("Database initialization failed")
        raise HTTPException(status_code=503, detail="Your personal records are temporarily unavailable. Please try again later.")


def _serialize_scan(row: dict[str, Any]) -> dict[str, Any]:
    created = row.get("created_at")
    if hasattr(created, "isoformat"):
        created = created.isoformat()
    return {
        "id": row.get("id"), "created_at": created,
        "plant_name": row.get("plant_name", ""),
        "filename": row.get("original_filename", ""),
        "prediction": pretty_label(row.get("prediction", "")),
        "confidence": float(row.get("confidence", 0)),
        "healthy_probability": float(row.get("healthy_probability", 0)),
        "risk": row.get("risk_level", ""),
        "predictions": row.get("predictions", []),
        "quality_note": row.get("quality_note", ""),
        "quality_metrics": row.get("quality_metrics", {}),
    }


def _analyze_image(image: Image.Image, filename: str, plant_name: str, session_id: str, include_gradcam: bool = False) -> dict[str, Any]:
    ok, quality_note, message = image_precheck(image)
    quality_metrics = image_quality_report(image)
    if not ok:
        return {"accepted": False, "message": message, "quality_note": quality_note, "quality_metrics": quality_metrics}
    model = _load_model()
    probs = np.asarray(model.predict(_preprocess(image), verbose=0)[0], dtype=np.float64)
    labels = _labels()
    order = np.argsort(probs)[::-1][:8]
    predictions = [
        {"label": labels[int(i)], "display": pretty_label(labels[int(i)]), "probability": float(probs[int(i)])}
        for i in order
    ]
    best_idx = int(order[0])
    label = labels[best_idx]
    confidence = float(probs[best_idx])
    healthy_prob = float(sum(probs[i] for i, name in enumerate(labels) if "healthy" in name.lower()))
    risk = "Lower apparent risk" if "healthy" in label.lower() else (
        "Higher concern; confirm locally" if confidence >= 0.70 else "Uncertain; confirm locally"
    )
    created_at = datetime.now(timezone.utc)
    scan_id = None
    saved = False
    if DATABASE_URL and SESSION_SECRET:
        try:
            _ensure_db()
            with _db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """INSERT INTO agriscan_scans
                        (session_id, created_at, plant_name, original_filename, prediction, confidence,
                         healthy_probability, risk_level, predictions, quality_note, quality_metrics)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s::jsonb) RETURNING id""",
                        (session_id, created_at, plant_name[:100], filename[:200], label, confidence,
                         healthy_prob, risk, json.dumps(predictions), quality_note, json.dumps(quality_metrics)),
                    )
                    scan_id = cur.fetchone()[0]
                    if plant_name.strip():
                        cur.execute(
                            "UPDATE agriscan_garden SET last_scan_id=%s WHERE id=(SELECT id FROM agriscan_garden WHERE session_id=%s AND plant_name=%s ORDER BY id DESC LIMIT 1)",
                            (scan_id, session_id, plant_name.strip()[:100]),
                        )
            saved = True
        except Exception:
            LOGGER.exception("Could not persist the scan record")
    uncertainty = _uncertainty(probs)
    overlay = _gradcam(image, best_idx) if include_gradcam else None
    return {
        "accepted": True, "scan_id": scan_id, "saved": saved,
        "created_at": created_at.isoformat(), "plant_name": plant_name[:100], "filename": filename[:200],
        "prediction": label, "display_prediction": pretty_label(label), "confidence": confidence,
        "healthy_probability": healthy_prob, "risk": risk, "predictions": predictions,
        "uncertainty": uncertainty, "quality_note": quality_note, "message": message,
        "quality_metrics": quality_metrics, "guidance": guidance_for(label), "gradcam_png_base64": overlay,
        "disclaimer": "This is an AI screening result, not a confirmed diagnosis. Model scores are not proven field accuracy.",
    }


def _csv_response(rows: list[dict[str, Any]], filename: str) -> Response:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {}
            for key, value in row.items():
                text_value = "" if value is None else str(value)
                if text_value[:1] in ("=", "+", "-", "@"):
                    text_value = "'" + text_value
                safe[key] = text_value
            writer.writerow(safe)
    return Response(buffer.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/", response_class=HTMLResponse)
async def homepage():
    if not INDEX_PATH.is_file():
        return HTMLResponse("AgriScan AI interface file is missing.", status_code=500)
    return HTMLResponse(INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "model_file_present": MODEL_PATH.is_file(),
        "label_file_present": LABELS_PATH.is_file(),
        "class_count": len(_labels()) if LABELS_PATH.is_file() else 0,
        "persistent_storage_configured": bool(DATABASE_URL),
        "secure_sessions_configured": bool(SESSION_SECRET),
    }


@app.get("/api/classes")
async def classes():
    return {"count": len(_labels()), "classes": [{"value": x, "label": pretty_label(x)} for x in _labels()]}


@app.post("/api/quality")
async def quality_check(file: UploadFile = File(...)):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    image = _safe_image(data)
    ok, note, message = image_precheck(image)
    return {"accepted": ok, "quality_note": note, "message": message, "metrics": image_quality_report(image)}


@app.post("/api/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    plant_name: str = Form(default=""),
    include_gradcam: bool = Form(default=False),
):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    image = _safe_image(data)
    try:
        result = await run_in_threadpool(_analyze_image, image, file.filename or "leaf-image", plant_name, request.state.session_id, include_gradcam)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Image analysis failed")
        raise HTTPException(status_code=500, detail="The image could not be analyzed. Please try another clear leaf photograph.") from exc
    return JSONResponse(result)


@app.post("/api/batch")
async def batch_analyze(
    request: Request,
    files: list[UploadFile] = File(...),
    plant_name: str = Form(default=""),
):
    if not files or len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Choose between 1 and {MAX_BATCH_FILES} photographs per batch.")
    total = 0
    results = []
    for upload in files:
        data = await upload.read(MAX_BATCH_TOTAL_BYTES + 1)
        total += len(data)
        if total > MAX_BATCH_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="The compressed batch must be smaller than 4 MB in total.")
        image = _safe_image(data)
        try:
            result = await run_in_threadpool(_analyze_image, image, upload.filename or "leaf-image", plant_name, request.state.session_id, False)
        except Exception as exc:
            result = {"accepted": False, "filename": upload.filename or "leaf-image", "message": "This image could not be analyzed."}
            LOGGER.warning("One batch image failed: %s", exc)
        results.append(result)
    accepted = [r for r in results if r.get("accepted")]
    return {"processed": len(results), "accepted": len(accepted), "results": results}


@app.get("/api/history")
async def history(request: Request, q: str = "", limit: int = 100):
    _require_db()
    limit = max(1, min(int(limit), 300))
    pattern = f"%{q.strip()[:120]}%"
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, created_at, plant_name, original_filename, prediction, confidence,
                   healthy_probability, risk_level, predictions, quality_note, quality_metrics
                   FROM agriscan_scans WHERE session_id=%s AND (%s='' OR plant_name ILIKE %s OR prediction ILIKE %s OR original_filename ILIKE %s)
                   ORDER BY created_at DESC LIMIT %s""",
                (request.state.session_id, q.strip(), pattern, pattern, pattern, limit),
            )
            rows = [dict(zip([d.name for d in cur.description], row)) for row in cur.fetchall()]
    return {"items": [_serialize_scan(row) for row in rows], "count": len(rows)}


@app.get("/api/history.csv")
async def history_csv(request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT id, created_at, plant_name, original_filename, prediction, confidence,
                healthy_probability, risk_level, quality_note FROM agriscan_scans
                WHERE session_id=%s ORDER BY created_at DESC LIMIT 10000""", (request.state.session_id,))
            names = [d.name for d in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
    return _csv_response(rows, "agriscan-scan-history.csv")


@app.get("/api/garden")
async def garden(request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT g.id, g.plant_name, g.crop_type, g.location_note, g.notes, g.created_at,
                g.last_scan_id, s.prediction AS latest_prediction, s.confidence AS latest_confidence
                FROM agriscan_garden g LEFT JOIN agriscan_scans s ON s.id=g.last_scan_id
                WHERE g.session_id=%s ORDER BY g.id DESC""", (request.state.session_id,))
            names = [d.name for d in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
    return {"items": [{**r, "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
                         "latest_confidence": float(r["latest_confidence"]) if r.get("latest_confidence") is not None else None,
                         "latest_prediction": pretty_label(r["latest_prediction"]) if r.get("latest_prediction") else None} for r in rows]}


@app.post("/api/garden")
async def garden_add(request: Request):
    payload = await request.json()
    name = str(payload.get("plant_name", "")).strip()[:100]
    crop = str(payload.get("crop_type", "")).strip()[:100]
    location = str(payload.get("location_note", "")).strip()[:300]
    notes = str(payload.get("notes", "")).strip()[:1000]
    if not name or not crop:
        raise HTTPException(status_code=422, detail="Plant name and crop type are required.")
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO agriscan_garden(session_id, plant_name, crop_type, location_note, notes, created_at)
                VALUES (%s,%s,%s,%s,%s,%s) RETURNING id""",
                (request.state.session_id, name, crop, location, notes, datetime.now(timezone.utc)))
            row_id = cur.fetchone()[0]
    return {"ok": True, "id": row_id, "message": "Plant added to your garden."}


@app.get("/api/garden.csv")
async def garden_csv(request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT id, plant_name, crop_type, location_note, notes, created_at
                FROM agriscan_garden WHERE session_id=%s ORDER BY id DESC""", (request.state.session_id,))
            names = [d.name for d in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
    return _csv_response(rows, "agriscan-my-garden.csv")


@app.get("/api/reminders")
async def reminders(request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT r.id, r.garden_id, g.plant_name, r.reminder_date, r.message, r.completed
                FROM agriscan_reminders r JOIN agriscan_garden g ON g.id=r.garden_id
                WHERE r.session_id=%s ORDER BY r.reminder_date, r.id""", (request.state.session_id,))
            names = [d.name for d in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
    return {"items": [{**r, "reminder_date": r["reminder_date"].isoformat(), "completed": bool(r["completed"])} for r in rows]}


@app.post("/api/reminders")
async def reminder_add(request: Request):
    payload = await request.json()
    try:
        garden_id = int(payload.get("garden_id"))
        reminder_date = date.fromisoformat(str(payload.get("reminder_date", "")))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Choose a valid garden plant and reminder date.")
    message = str(payload.get("message", "Recheck the plant and take a new photo")).strip()[:300]
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM agriscan_garden WHERE id=%s AND session_id=%s", (garden_id, request.state.session_id))
            if cur.fetchone() is None:
                raise HTTPException(status_code=404, detail="Garden plant not found.")
            cur.execute("""INSERT INTO agriscan_reminders(session_id, garden_id, reminder_date, message, created_at)
                VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                (request.state.session_id, garden_id, reminder_date, message or "Recheck plant", datetime.now(timezone.utc)))
            rid = cur.fetchone()[0]
    return {"ok": True, "id": rid, "message": "Reminder saved. This version does not send push notifications."}


@app.patch("/api/reminders/{reminder_id}/complete")
async def reminder_complete(reminder_id: int, request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE agriscan_reminders SET completed=TRUE WHERE id=%s AND session_id=%s RETURNING id", (reminder_id, request.state.session_id))
            if cur.fetchone() is None:
                raise HTTPException(status_code=404, detail="Reminder not found.")
    return {"ok": True}


@app.get("/api/analytics")
async def analytics(request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT COUNT(*) AS total, AVG(confidence) AS mean_confidence,
                COUNT(DISTINCT prediction) AS distinct_predictions,
                COUNT(*) FILTER (WHERE confidence >= 0.8) AS high_score
                FROM agriscan_scans WHERE session_id=%s""", (request.state.session_id,))
            row = cur.fetchone()
            cur.execute("""SELECT prediction, COUNT(*) AS count FROM agriscan_scans
                WHERE session_id=%s GROUP BY prediction ORDER BY count DESC LIMIT 12""", (request.state.session_id,))
            classes_rows = cur.fetchall()
            cur.execute("""SELECT date_trunc('month', created_at)::date AS month, COUNT(*)
                FROM agriscan_scans WHERE session_id=%s GROUP BY month ORDER BY month DESC LIMIT 12""", (request.state.session_id,))
            month_rows = cur.fetchall()
    return {
        "total_scans": int(row[0] or 0), "mean_model_score": round(float(row[1] or 0), 4),
        "distinct_predicted_classes": int(row[2] or 0), "scans_at_or_above_80_percent": int(row[3] or 0),
        "class_counts": [{"prediction": pretty_label(x[0]), "count": int(x[1])} for x in classes_rows],
        "monthly_scans": [{"month": x[0].isoformat(), "count": int(x[1])} for x in month_rows],
        "note": "These are summaries of model outputs, not measurements of diagnostic accuracy.",
    }


@app.get("/api/scans/{scan_id}/report.pdf")
async def scan_pdf(scan_id: int, request: Request):
    _require_db()
    with _db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT id, created_at, plant_name, original_filename, prediction, confidence,
                healthy_probability, risk_level, quality_note FROM agriscan_scans
                WHERE id=%s AND session_id=%s""", (scan_id, request.state.session_id))
            row = cur.fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Scan record not found.")
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm)
        styles = getSampleStyleSheet()
        story = [Paragraph("AgriScan AI — Plant Health Screening Report", styles["Title"]), Spacer(1, 8),
                 Paragraph("Research prototype. This report is not a confirmed diagnosis or pesticide prescription.", styles["Italic"]), Spacer(1, 12)]
        fields = [["Field", "Result"], ["Scan ID", str(row[0])], ["Date", row[1].isoformat()],
                  ["Plant name", row[2] or "Not supplied"], ["Image", row[3] or "Uploaded image"],
                  ["Top prediction", pretty_label(row[4])], ["Top-class model score", f"{float(row[5]):.1%}"],
                  ["Healthy-class score", f"{float(row[6]):.1%}"], ["Risk note", row[7]], ["Photo quality", row[8]]]
        table = Table(fields, colWidths=[48*mm, 112*mm])
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#155C3B")),
                                   ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#D6E3D9")),
                                   ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 7),
                                   ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2F8F3")])]))
        story.extend([table, Spacer(1, 12), Paragraph("Review several leaves and consult a qualified local agricultural professional before taking treatment decisions.", styles["BodyText"])])
        doc.build(story)
        buffer.seek(0)
        return Response(buffer.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="agriscan-scan-{scan_id}.pdf"'})
    except Exception as exc:
        LOGGER.exception("PDF report generation failed")
        raise HTTPException(status_code=500, detail="The PDF report could not be generated.") from exc


@app.get("/api/lab/summary")
async def lab_summary(request: Request):
    return await analytics(request)
