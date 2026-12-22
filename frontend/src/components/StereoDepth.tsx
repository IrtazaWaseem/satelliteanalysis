import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";

import {
  computeStereoDepth,
  type StereoDepthResponse,
} from "../schemas/terrainRisk";

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_FILE_SIZE = 10 * 1024 * 1024;

export function StereoDepth() {
  const [leftFile, setLeftFile] = useState<File | null>(null);
  const [rightFile, setRightFile] = useState<File | null>(null);
  const [leftPreview, setLeftPreview] = useState<string | null>(null);
  const [rightPreview, setRightPreview] = useState<string | null>(null);

  const [windowSize, setWindowSize] = useState<"both" | "3x3" | "20x20">("both");
  const [baselineM, setBaselineM] = useState("0.5");
  const [focalLengthPx, setFocalLengthPx] = useState("700");
  const [maxDisparity, setMaxDisparity] = useState("64");

  const [result, setResult] = useState<StereoDepthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  useEffect(() => {
    if (!leftFile) {
      setLeftPreview(null);
      return;
    }
    const url = URL.createObjectURL(leftFile);
    setLeftPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [leftFile]);

  useEffect(() => {
    if (!rightFile) {
      setRightPreview(null);
      return;
    }
    const url = URL.createObjectURL(rightFile);
    setRightPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [rightFile]);

  function validateFile(
    e: ChangeEvent<HTMLInputElement>,
    setter: (f: File | null) => void,
    side: string
  ) {
    setError(null);
    setResult(null);

    const file = e.target.files?.[0] ?? null;
    if (!file) {
      setter(null);
      return;
    }

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError(`${side} image must be PNG, JPG, or WebP.`);
      setter(null);
      e.target.value = "";
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setError(`${side} image must not exceed 10 MB.`);
      setter(null);
      e.target.value = "";
      return;
    }

    setter(file);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    if (!leftFile || !rightFile) {
      setError("Please select both Left and Right stereo images.");
      return;
    }

    setError(null);
    setResult(null);
    setIsSubmitting(true);

    try {
      const response = await computeStereoDepth({
        leftFile,
        rightFile,
        windowSize,
        baselineM: Number(baselineM),
        focalLengthPx: Number(focalLengthPx),
        maxDisparity: Number(maxDisparity),
      });
      setResult(response);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unexpected stereo depth error."
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleClear() {
    setLeftFile(null);
    setRightFile(null);
    setResult(null);
    setError(null);

    const leftInput = document.getElementById(
      "stereo-left-input"
    ) as HTMLInputElement | null;
    const rightInput = document.getElementById(
      "stereo-right-input"
    ) as HTMLInputElement | null;
    if (leftInput) leftInput.value = "";
    if (rightInput) rightInput.value = "";
  }

  return (
    <div className="stereo-depth">
      <div className="workspace-heading">
        <div>
          <p className="workspace-eyebrow">STEREO VISION &amp; DEPTH</p>
          <h2>Stereo Disparity &amp; Elevation Estimation</h2>
          <p>
            Upload a rectified left/right stereo pair to compute SSD disparity
            maps (3×3 vs. 20×20 windows) and metric depth Z = (B × f) / d.
          </p>
        </div>
        <span className="workspace-tag">SSD Stereo Matching</span>
      </div>

      <form className="uploader-card" onSubmit={handleSubmit}>
        <div className="stereo-upload-grid">
          <div>
            <label htmlFor="stereo-left-input" className="file-dropzone">
              <span className="dropzone-title">
                {leftFile ? leftFile.name : "Upload Left Stereo Image"}
              </span>
              <span className="dropzone-subtitle">
                PNG, JPG, or WebP (max 10 MB)
              </span>
              <input
                id="stereo-left-input"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={(e) => validateFile(e, setLeftFile, "Left")}
                disabled={isSubmitting}
                className="sr-only"
              />
            </label>
            {leftPreview && (
              <div className="preview-box">
                <img
                  src={leftPreview}
                  alt="Left stereo preview"
                  className="preview-img"
                />
              </div>
            )}
          </div>

          <div>
            <label htmlFor="stereo-right-input" className="file-dropzone">
              <span className="dropzone-title">
                {rightFile ? rightFile.name : "Upload Right Stereo Image"}
              </span>
              <span className="dropzone-subtitle">
                Must match Left resolution
              </span>
              <input
                id="stereo-right-input"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                onChange={(e) => validateFile(e, setRightFile, "Right")}
                disabled={isSubmitting}
                className="sr-only"
              />
            </label>
            {rightPreview && (
              <div className="preview-box">
                <img
                  src={rightPreview}
                  alt="Right stereo preview"
                  className="preview-img"
                />
              </div>
            )}
          </div>
        </div>

        <div className="stereo-params-grid">
          <label className="flood-field">
            <span>SSD Window Size</span>
            <select
              value={windowSize}
              onChange={(e) => {
                setWindowSize(e.target.value as "both" | "3x3" | "20x20");
                setResult(null);
              }}
              disabled={isSubmitting}
            >
              <option value="both">Compare 3×3 vs. 20×20</option>
              <option value="3x3">3×3 Window Only (Fine Detail)</option>
              <option value="20x20">20×20 Window Only (Smoother)</option>
            </select>
          </label>

          <label className="flood-field">
            <span>Baseline B (metres)</span>
            <input
              type="number"
              min="0.01"
              step="any"
              required
              value={baselineM}
              onChange={(e) => {
                setBaselineM(e.target.value);
                setResult(null);
              }}
              disabled={isSubmitting}
            />
          </label>

          <label className="flood-field">
            <span>Focal Length f (px)</span>
            <input
              type="number"
              min="1"
              step="any"
              required
              value={focalLengthPx}
              onChange={(e) => {
                setFocalLengthPx(e.target.value);
                setResult(null);
              }}
              disabled={isSubmitting}
            />
          </label>

          <label className="flood-field">
            <span>Max Disparity (px)</span>
            <input
              type="number"
              min="8"
              max="128"
              step="1"
              required
              value={maxDisparity}
              onChange={(e) => {
                setMaxDisparity(e.target.value);
                setResult(null);
              }}
              disabled={isSubmitting}
            />
          </label>
        </div>

        <div className="action-row">
          <button
            type="submit"
            className="btn-primary"
            disabled={!leftFile || !rightFile || isSubmitting}
          >
            {isSubmitting ? "Computing Disparity..." : "Compute Stereo Depth"}
          </button>

          {(leftFile || rightFile || result) && !isSubmitting && (
            <button
              type="button"
              className="btn-secondary"
              onClick={handleClear}
            >
              Clear
            </button>
          )}
        </div>
      </form>

      {error && (
        <div className="alert-error" role="alert">
          <strong>Stereo Error:</strong> {error}
        </div>
      )}

      {result && (
        <section className="report-grid" aria-live="polite">
          <article className="panel full-span">
            <div className="panel-header">
              <h2>Stereo Calibration &amp; Processing Summary</h2>
              <span className="pill">
                {result.image_width}×{result.image_height} px • max d ={" "}
                {result.max_disparity}
              </span>
            </div>
            <p className="muted-label">
              Effective Focal Length: <strong>{result.focal_length_px} px</strong>{" "}
              | Baseline: <strong>{result.baseline_m} m</strong> | Formula:{" "}
              <strong>Z = (B × f) / d</strong>
            </p>
          </article>

          {result.results.map((item) => {
            const hasReliableDepth = item.valid_pixel_pct > 0;
            return (
              <article key={item.window_size} className="panel full-span">
                <div className="panel-header">
                  <h2>SSD Window {item.window_size}</h2>
                  <span className="workspace-tag">
                    {item.runtime_ms.toFixed(1)} ms • {item.valid_pixel_pct}%
                    valid
                  </span>
                </div>

                {!hasReliableDepth ? (
                  <p className="muted-label">
                    No reliable depth detected — images appear identical,
                    unmatched, or lack sufficient texture.
                  </p>
                ) : (
                  <div className="cv-metrics-grid cv-metrics-grid--expanded">
                    <div className="cv-stat">
                      <span className="cv-label">Mean Disparity</span>
                      <span className="cv-value">{item.mean_disparity} px</span>
                    </div>
                    <div className="cv-stat">
                      <span className="cv-label">Disparity Range</span>
                      <span className="cv-value">
                        {item.min_disparity}–{item.max_disparity} px
                      </span>
                    </div>
                    <div className="cv-stat">
                      <span className="cv-label">Mean Depth (Z)</span>
                      <span className="cv-value">{item.mean_depth_m} m</span>
                    </div>
                    <div className="cv-stat">
                      <span className="cv-label">Depth Range</span>
                      <span className="cv-value">
                        {item.min_depth_m}–{item.max_depth_m} m
                      </span>
                    </div>
                  </div>
                )}

                <div className="stereo-heatmaps-grid">
                  <figure className="cv-stage-card">
                    <div className="cv-stage-header">
                      <span className="cv-stage-badge">D</span>
                      <strong>Disparity Heatmap ({item.window_size})</strong>
                    </div>
                    <div className="cv-stage-frame stereo-frame">
                      <img
                        src={item.disparity_heatmap}
                        alt={`Disparity heatmap for ${item.window_size} SSD`}
                        className="cv-stage-img"
                      />
                    </div>
                    <figcaption className="cv-stage-caption">
                      Warmer colors indicate larger pixel shift (closer
                      objects); unmatched pixels are masked black.
                    </figcaption>
                  </figure>

                  <figure className="cv-stage-card">
                    <div className="cv-stage-header">
                      <span className="cv-stage-badge">Z</span>
                      <strong>Depth Map Heatmap ({item.window_size})</strong>
                    </div>
                    <div className="cv-stage-frame stereo-frame">
                      <img
                        src={item.depth_heatmap}
                        alt={`Depth heatmap for ${item.window_size} SSD`}
                        className="cv-stage-img"
                      />
                    </div>
                    <figcaption className="cv-stage-caption">
                      Computed from Z = (B × f) / d with 5th–95th percentile
                      contrast clipping.
                    </figcaption>
                  </figure>
                </div>
              </article>
            );
          })}
        </section>
      )}
    </div>
  );
}
