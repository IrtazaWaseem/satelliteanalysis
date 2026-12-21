import { useEffect, useState } from "react";
import { AnalysisReport } from "./components/AnalysisReport";
import { FloodAssessment } from "./components/FloodAssessment";
import { ImageUploader } from "./components/ImageUploader";
import { StereoDepth } from "./components/StereoDepth";
import {
  analyzeTerrainImage,
  checkBackendHealth,
  getApiBaseUrl,
  resetApiBaseUrl,
  setApiBaseUrl,
  type TerrainAnalysisResponse,
} from "./schemas/terrainRisk";

type Module = "image-analysis" | "risk-assessment" | "stereo-depth";
type ApiStatus = "checking" | "online" | "offline";

const moduleDetails = {
  "image-analysis": {
    eyebrow: "MODULE 01",
    title: "Satellite Image Analysis",
    description:
      "Upload a satellite image to classify land cover, inspect 6 OpenCV stages, and generate an LLM intelligence report.",
    checklist: [
      "Upload a PNG, JPG, or WebP satellite image",
      "Classify land cover using the EuroSAT CNN",
      "Extract water and vegetation HSV masks",
      "Apply Gaussian denoising + 3×3 sharpening filter",
      "Compute Sobel gradient magnitude and Canny edges",
      "Rectify tilted views via 4-point warpPerspective",
      "Generate BLIP caption, ViT check & 4-section LLM report",
    ],
  },
  "risk-assessment": {
    eyebrow: "MODULE 02",
    title: "Flood Susceptibility Assessment",
    description:
      "Assess geographical flood susceptibility using terrain and hydrological information.",
    checklist: [
      "Enter elevation from a Digital Elevation Model",
      "Enter terrain slope in degrees",
      "Provide historical water occurrence (%)",
      "Select the ESA WorldCover land-cover category",
      "Provide upstream flow accumulation",
      "Run the trained flood-susceptibility MLP",
    ],
  },
  "stereo-depth": {
    eyebrow: "MODULE 03",
    title: "Stereo Depth & Elevation",
    description:
      "Compute dense disparity and metric terrain depth from rectified left/right stereo pairs.",
    checklist: [
      "Upload matching Left and Right stereo images",
      "Select 3×3 vs. 20×20 SSD window comparison",
      "Configure camera baseline B and focal length f",
      "Run Sum of Square Differences (SSD) matching",
      "Convert disparity d into depth Z = (B × f) / d",
      "Compare disparity sharpness vs. smoothness",
    ],
  },
};

export function App() {
  const [activeModule, setActiveModule] = useState<Module>("image-analysis");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<TerrainAnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Configurable backend URL (supports localhost & Google Colab pyngrok tunnels)
  const [apiUrlInput, setApiUrlInput] = useState(() => getApiBaseUrl());
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");

  async function verifyBackend(urlToCheck: string) {
    setApiStatus("checking");
    try {
      await checkBackendHealth(urlToCheck);
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  }

  useEffect(() => {
    void verifyBackend(getApiBaseUrl());
  }, []);

  function handleSaveApiUrl() {
    const saved = setApiBaseUrl(apiUrlInput);
    setApiUrlInput(saved);
    void verifyBackend(saved);
  }

  function handleResetApiUrl() {
    const fallback = resetApiBaseUrl();
    setApiUrlInput(fallback);
    void verifyBackend(fallback);
  }

  async function handleAnalyze(file: File) {
    setIsSubmitting(true);
    setError(null);
    setResult(null);

    try {
      const validated = await analyzeTerrainImage(file);
      setResult(validated);
    } catch (err) {
      setResult(null);
      setError(
        err instanceof Error ? err.message : "Unexpected error occurred."
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleModuleChange(module: Module) {
    if (isSubmitting) return;
    setActiveModule(module);
    setError(null);
    setResult(null);
    setSelectedFile(null);
  }

  const details = moduleDetails[activeModule];

  return (
    <main className="app-shell">
      <header className="app-header app-header--with-config">
        <div className="app-header-main">
          <div className="brand-mark" aria-hidden="true">
            SA
          </div>
          <div className="header-copy">
            <p className="header-eyebrow">COMPUTER VISION PROJECT</p>
            <h1>Satellite Analysis and Risk Assessment</h1>
            <p className="subtitle">
              Explore satellite imagery, classify land cover, compute stereo
              depth, and generate grounded geospatial intelligence reports.
            </p>
          </div>
        </div>

        <div className="api-config-bar" aria-label="Backend API configuration">
          <div className="api-config-label-row">
            <label htmlFor="backend-api-url">Backend API URL (Local / Colab ngrok)</label>
            <span className={`api-status api-status--${apiStatus}`}>
              {apiStatus === "online"
                ? "Connected"
                : apiStatus === "checking"
                  ? "Checking..."
                  : "Offline"}
            </span>
          </div>
          <div className="api-config-controls">
            <input
              id="backend-api-url"
              type="url"
              value={apiUrlInput}
              onChange={(e) => setApiUrlInput(e.target.value)}
              placeholder="http://localhost:8000 or [https://xxxx.ngrok-free.app](https://xxxx.ngrok-free.app)"
            />
            <button
              type="button"
              className="btn-secondary"
              onClick={handleSaveApiUrl}
            >
              Save &amp; Test
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleResetApiUrl}
            >
              Reset
            </button>
          </div>
        </div>
      </header>

      <nav className="module-switcher" aria-label="Project modules">
        <button
          type="button"
          className={`module-tab ${activeModule === "image-analysis" ? "active" : ""}`}
          aria-pressed={activeModule === "image-analysis"}
          onClick={() => handleModuleChange("image-analysis")}
          disabled={isSubmitting}
        >
          <span className="module-tab-number">01</span>
          <span className="module-tab-copy">
            <strong>Satellite Image Analysis</strong>
            <small>CNN, OpenCV &amp; LLM report</small>
          </span>
        </button>

        <button
          type="button"
          className={`module-tab ${activeModule === "risk-assessment" ? "active" : ""}`}
          aria-pressed={activeModule === "risk-assessment"}
          onClick={() => handleModuleChange("risk-assessment")}
          disabled={isSubmitting}
        >
          <span className="module-tab-number">02</span>
          <span className="module-tab-copy">
            <strong>Flood Risk Assessment</strong>
            <small>Geographical susceptibility MLP</small>
          </span>
        </button>

        <button
          type="button"
          className={`module-tab ${activeModule === "stereo-depth" ? "active" : ""}`}
          aria-pressed={activeModule === "stereo-depth"}
          onClick={() => handleModuleChange("stereo-depth")}
          disabled={isSubmitting}
        >
          <span className="module-tab-number">03</span>
          <span className="module-tab-copy">
            <strong>Stereo Depth</strong>
            <small>3×3 vs. 20×20 SSD disparity</small>
          </span>
        </button>
      </nav>

      <div className="workspace-layout">
        <aside className="module-sidebar">
          <p className="sidebar-eyebrow">{details.eyebrow}</p>
          <h2>Module Checklist</h2>
          <p className="sidebar-description">{details.description}</p>

          <ul className="module-checklist">
            {details.checklist.map((item, index) => (
              <li key={item}>
                <span className="checklist-number">{index + 1}</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>

          <div className="sidebar-note">
            <strong>Note</strong>
            <p>
              {activeModule === "image-analysis"
                ? "Visual OpenCV features, CNN labels, and the 4-section report operate on uploaded RGB tiles."
                : activeModule === "risk-assessment"
                  ? "A normal JPG or PNG image alone cannot provide reliable elevation or flow-accumulation measurements."
                  : "Upload rectified stereo pairs of identical resolution (e.g., Middlebury or US3D stereo crops) for accurate SSD matching."}
            </p>
          </div>
        </aside>

        <section className="module-workspace">
          {activeModule === "image-analysis" ? (
            <>
              <div className="workspace-heading">
                <div>
                  <p className="workspace-eyebrow">IMAGE PROCESSING &amp; AI REPORTING</p>
                  <h2>Analyse a Satellite Image</h2>
                  <p>
                    Select an image to run land-cover classification, 6-stage
                    OpenCV extraction, and automated intelligence reporting.
                  </p>
                </div>
                <span className="workspace-tag">CNN + OpenCV + LLM</span>
              </div>

              <ImageUploader
                selectedFile={selectedFile}
                isSubmitting={isSubmitting}
                onFileSelect={(file) => {
                  setSelectedFile(file);
                  setResult(null);
                  setError(null);
                }}
                onSubmit={handleAnalyze}
              />

              {error && (
                <div className="alert-error" role="alert">
                  <strong>Analysis Error:</strong> {error}
                </div>
              )}

              {result && <AnalysisReport data={result} />}
            </>
          ) : activeModule === "risk-assessment" ? (
            <FloodAssessment/>
          ) : (
            <StereoDepth/>
          )}
        </section>
      </div>

      <footer className="app-footer">
        <span>Satellite Analysis and Risk Assessment</span>
        <span>Computer Vision Project</span>
      </footer>
    </main>
  );
}

export default App;
