# AgriScan AI — Light Mode Report Update

This is a **frontend-only** update for the existing `agriscan-ai-vercel` Vercel project.

## Files

- `index.html` — replacement homepage and interface.

## Design updates

- Daylight-friendly palette: `#F6F8F5` canvas, white cards, `#EEF2EC` recessed panels, `#D5DDD2` borders, botanical ink and `#1F6F4A` brand green.
- Clearer helper-text contrast and a more compact scanner hero / upload area.
- Screening context row with plot label, timestamp, a New screening action and semantic status.
- Two-column report hero: original leaf photograph and verdict / model score; optional toggle to the existing Grad-CAM image when the API returned one.
- Observe / verify / prevent cards before the charts.
- Five ranked model outputs and a compact stacked bar for the top five outputs versus the remaining classes.
- Photograph diagnostics and model-output diagnostics inside a `<details>` drawer, closed by default.
- Green is reserved for a healthy-class output; amber is used for confirmation. Red is only used when backend guidance explicitly indicates urgent / severe language. A high softmax score alone is not treated as disease severity.
- Responsive desktop and mobile layouts.

## Deploy to GitHub / Vercel

1. Download and extract this update ZIP.
2. Open `pujarganesh16-sketch/agriscan-ai-vercel` on GitHub.
3. Replace the repository-root `index.html` with this file.
4. Commit the change to `main`.
5. Vercel should automatically create a deployment. Check that it uses the new commit and reaches **Ready**.

**Do not replace or delete** `app.py`, `pyproject.toml`, `vercel.json`, `agriscan_model.keras`, or `class_labels.json`. No dependencies or environment variables are changed by this update.

## API compatibility

This page continues to call the existing endpoints, including `/api/analyze`, `/api/quality`, `/api/batch`, `/api/history`, `/api/garden`, `/api/reminders`, and `/api/analytics`. The report layout uses the existing response fields. It displays the five leading items returned by the current ranked-predictions response; it does not calculate new disease predictions.

## Scientific interpretation

The displayed score is the classifier's output score, not calibrated disease probability, measured field accuracy, or disease severity. RGB / HSV / brightness / contrast / sharpness measurements describe the image, not disease severity. The attention overlay is not a lesion segmentation mask or proof of the model's reasoning. Confirm important findings with a qualified local agricultural professional.

## Rollback

If the new interface has a problem, use GitHub's file history for `index.html` to restore the previous version, or revert the commit that introduced this update. The model and backend are unchanged.
