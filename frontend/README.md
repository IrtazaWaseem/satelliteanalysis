# Multimodal Satellite Image Analysis & Geospatial Risk Assessment

A stateless two-tier full-stack Computer Vision and Geospatial Intelligence application combining classical OpenCV processing, deep learning land-cover classification (EuroSAT CNN), hydrological flood susceptibility modeling (Dense MLP), stereo disparity depth estimation (3×3 vs. 20×20 SSD), and grounded multimodal reporting (BLIP, ViT, and Gemini).

## Architecture

```text
React 19 + TypeScript + Zod (Vite)
        │  Multipart uploads / JSON requests
        │  Configurable API URL (localhost or Google Colab pyngrok)
        ▼
FastAPI Backend (Python 3.12)
  ├── Module 01: 6-Stage OpenCV Pipeline + EuroSAT CNN (MobileNetV2)
  ├── Module 02: Flood Susceptibility Dense MLP + ColumnTransformer
  ├── Module 03: Vectorized SSD Stereo Disparity (3×3 vs. 20×20) & Depth Z = (B × f) / d
  └── Reporting: BLIP Captioning + ViT Verification + Gemini 3.5 Flash-Lite JSON Report
Modules & EndpointsModuleEndpointSummaryHealthGET /healthReports runtime status, Gemini model/configuration state, and HF vision flagsModule 01POST /api/v1/analyze10-class EuroSAT CNN classification, 5 OpenCV metrics, 6 Base64 PNG visual stages, and 4-section intelligence reportModule 01bPOST /api/v1/reports/regenerateRegenerates the 4-section report for a selected tone and focus_area with .md/.json export in the UIModule 02POST /api/v1/flood-assessmentFlood susceptibility MLP scoring elevation, slope, water occurrence, ESA WorldCover class, and log1p(flow_accumulation)Module 03POST /api/v1/stereo/compute-depthSSD stereo matching comparing 3×3 vs. 20×20 windows with disparity (TURBO) and depth (INFERNO) heatmapsProject Layoutsatelliteanalysis/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Settings, .env loading & Gemini model presets
│   │   ├── main.py                    # FastAPI app, lifespan model loading & CORS
│   │   ├── schemas.py                 # Pydantic v2 contracts
│   │   └── services/
│   │       ├── cv_metrics.py
│   │       ├── inference.py
│   │       ├── reporting.py
│   │       ├── risk_assessment.py
│   │       └── stereo.py
│   ├── models/
│   │   ├── eurosat_cnn.keras
│   │   ├── flood_susceptibility_mlp.keras
│   │   ├── flood_preprocessor.pkl
│   │   ├── eurosat_models.ipynb
│   │   └── flood_risk_training.ipynb
│   ├── tests/
│   │   ├── test_api_pipeline.py
│   │   ├── test_gemini_models.py
│   │   ├── test_live_connectivity.py
│   │   └── test_modules_unit.py
│   ├── .env.example
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   ├── schemas/terrainRisk.ts
│   │   └── components/
│   │       ├── AnalysisModeBadge.tsx
│   │       ├── AnalysisReport.tsx
│   │       ├── FloodAssessment.tsx
│   │       ├── ImageUploader.tsx
│   │       └── StereoDepth.tsx
│   └── package.json
├── .gitignore
├── LICENSE
└── README.md
Local Setup1. BackendPowerShellcd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
Edit backend/.env and set your GEMINI_API_KEY (the app also falls back to a deterministic JSON-grounded template if no key is provided):Code snippetGEMINI_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_THINKING_LEVEL=minimal
ENABLE_HF_VISION=false
ENABLE_VIT=false
CORS_ORIGINS=http://localhost:5173,[http://127.0.0.1:5173](http://127.0.0.1:5173)
Start the API:PowerShellpython run.py
2. FrontendPowerShellcd frontend
npm install
npm run build
npm run dev
Open http://localhost:5173. Use the header Backend API URL bar to switch between http://localhost:8000 and a remote Google Colab pyngrok URL.TestingPowerShellcd backend
.\.venv\Scripts\Activate.ps1
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"

python tests/test_gemini_models.py
pytest -p no:huggingface_hub -v -s tests/test_modules_unit.py
pytest -p no:huggingface_hub -v -s tests/test_api_pipeline.py
python tests/test_live_connectivity.py
Google Colab Pro GPU HostingAdd GEMINI_API_KEY and NGROK_AUTHTOKEN to Colab Secrets.Clone the repository in Colab, install the backend requirements plus pyngrok, set ENABLE_HF_VISION=true, ENABLE_VIT=true, and CORS_ORIGINS=*, and expose port 8000 with pyngrok.Paste the https://xxxx.ngrok-free.app URL into the frontend Backend API URL bar and click Save & Test.LicenseMIT License — see LICENSE.
### Write, Stage, Commit & Push in PowerShell

Run from `C:\Users\irtaz_gqvvwxm\OneDrive\Desktop\satelliteanalysis`:

```powershell
$readme = @'
# Multimodal Satellite Image Analysis & Geospatial Risk Assessment
'@
# Paste the full markdown above between @' and '@ if creating via script, or save directly in VS Code as README.md

git check-ignore -v backend/.env backend/.venv frontend/node_modules
git status
git add README.md .
git commit -m "Add README and commit CV/ML pipeline, tests, and audit fixes"
git push
