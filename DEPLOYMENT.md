# AgriPest — Production Deployment Guide

AgriPest runs as a **single Python 3.11 web service** using Flask + Gunicorn, serving both the frontend UI (`AI_PROJECT/ai/`) and API endpoints (`/health`, `/analyze`, `/predict-detailed`, `/api/...`) from the same public origin.

---

## 1. Platform Comparison & Verified Pricing

| Platform | Why Free Tier Is Not Enough | Minimum Recommended Plan & Pricing |
| :--- | :--- | :--- |
| **Render** (Preferred Blueprint: `render.yaml`) | Free web services have **512 MB RAM** (TensorFlow 2.16 + EfficientNetB0 exceeds 512 MB) and **do not support persistent disks** (SQLite + uploads + `.keras` weights would be lost on every restart/redeploy). | **Standard Web Service** (`2 GB RAM`, **$25/month**) + **Persistent Disk** (**$0.25/GB/month**, e.g. 2 GB = **$0.50/month**). Total: **~$25.50/month**. |
| **Railway** (Alternative) | No permanent free tier with persistent volumes. | **Hobby Plan** (**$5/month** base credit) + metered RAM (**$10/GB/month**) + CPU (**$20/vCPU/month**) + Persistent Volume (**$0.15/GB/month**). A 24/7 ~1 GB TensorFlow service typically costs **~$10–$15/month**. |

---

## 2. Production Environment Variables

Configure these in your Render / Railway dashboard (never commit `.env` or secrets to GitHub):

| Variable | Value | Notes |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `<your-gemini-api-key>` | **Secret** — enables Gemini insect/non-insect verification & fallback. |
| `MODEL_PATH` | `/var/data/models/best_efficientnetb0_multiclass_candidate.keras` | Path on persistent disk where the 10-class `.keras` model is stored. |
| `AGRIPEST_DATA_DIR` | `/var/data/agripest` | Persistent directory for SQLite DB, `uploads/`, and `backups/`. |
| `SERVE_FRONTEND` | `true` | Serves `AI_PROJECT/ai/` from the same Flask/Gunicorn origin. |
| `FLASK_DEBUG` | `false` | Must remain `false` in production. |
| `CORS_ORIGINS` | `https://<your-public-domain>` | Restrict CORS strictly to your deployed HTTPS origin. |
| `CONFIDENCE_THRESHOLD` | `0.60` | Minimum top-class probability before flagging uncertain. |
| `VERIFY_NON_INSECT_WITH_GEMINI` | `true` | Prevents non-insect images from being forced into 10 insect classes. |
| `MODEL_DOWNLOAD_URL` | *(Optional)* `https://...` | Pre-signed private URL to download the `.keras` model once to `MODEL_PATH` if not uploaded manually. |

---

## 3. Deploying on Render (Using `render.yaml`)

1. Push your repository to GitHub (already done; `.keras` weights, `.env`, `data/`, and `datasets/` remain excluded).
2. In the **Render Dashboard**, click **New + → Blueprint**, connect `Tushar-1208-cyber/AI_PROJECT`, and review `render.yaml`.
3. Approve the **Standard** plan (`2 GB RAM`) + `agripest-data` persistent disk (`/var/data`, `2 GB`) and enter your `GEMINI_API_KEY` and `CORS_ORIGINS` (`https://<your-service>.onrender.com`).
4. **Place the 10-class model on the persistent disk** (choose either option):
   - **Option A (`MODEL_DOWNLOAD_URL`):** Host `AI_PROJECT/best_efficientnetb0_multiclass_candidate.keras` in a private bucket / release asset with a signed URL and set `MODEL_DOWNLOAD_URL` in Render env vars. The backend downloads it once to `/var/data/models/best_efficientnetb0_multiclass_candidate.keras` at startup.
   - **Option B (Render Shell / `scp`):** Open the Render service **Shell** tab and transfer `best_efficientnetb0_multiclass_candidate.keras` into `/var/data/models/best_efficientnetb0_multiclass_candidate.keras`, then restart the service.
5. Verify `/health` returns HTTP `200` with `"multiclass_ready": true` and all 10 classes.

---

## 4. Local Development (Unchanged)

Run `.\start.ps1` from the repository root. Local development continues to run the static frontend on `http://localhost:8000` and Flask backend on `http://127.0.0.1:5000` using `AI_PROJECT/best_efficientnetb0_multiclass_candidate.keras`.
