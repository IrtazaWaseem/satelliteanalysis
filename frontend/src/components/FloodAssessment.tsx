import { useState, type FormEvent } from "react";

import {
  assessFloodSusceptibility,
  type FloodAssessmentResponse,
} from "../schemas/terrainRisk";

interface FloodFormData {
  elevation: string;
  slope: string;
  water_occurrence: string;
  landcover: string;
  flow_accumulation: string;
}

const initialForm: FloodFormData = {
  elevation: "",
  slope: "",
  water_occurrence: "",
  landcover: "",
  flow_accumulation: "",
};

const LAND_COVER_OPTIONS = [
  { value: "10", label: "Tree cover" },
  { value: "20", label: "Shrubland" },
  { value: "30", label: "Grassland" },
  { value: "40", label: "Cropland" },
  { value: "50", label: "Built-up" },
  { value: "60", label: "Bare or sparse vegetation" },
  { value: "80", label: "Permanent water bodies" },
  { value: "90", label: "Herbaceous wetland" },
  { value: "95", label: "Mangroves" },
  { value: "100", label: "Moss and lichen" },
];

export function FloodAssessment() {
  const [form, setForm] = useState<FloodFormData>(initialForm);
  const [result, setResult] = useState<FloodAssessmentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  function handleChange(field: keyof FloodFormData, value: string) {
    setForm((previous) => ({
      ...previous,
      [field]: value,
    }));

    setResult(null);
    setError(null);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    setError(null);
    setResult(null);
    setIsSubmitting(true);

    try {
      const data = {
        elevation: Number(form.elevation),
        slope: Number(form.slope),
        water_occurrence: Number(form.water_occurrence),
        landcover: Number(form.landcover),
        flow_accumulation: Number(form.flow_accumulation),
      };

      const response = await assessFloodSusceptibility(data);
      setResult(response);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unexpected flood assessment error."
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleClear() {
    setForm(initialForm);
    setResult(null);
    setError(null);
  }

  const scorePercent = result ? (result.model_score * 100).toFixed(1) : "0.0";

  return (
    <div className="flood-assessment">
      <div className="workspace-heading">
        <div>
          <p className="workspace-eyebrow">GEOGRAPHICAL ANALYSIS</p>
          <h2>Flood Susceptibility Assessment</h2>
          <p>
            Enter geographical features to assess susceptibility using the
            trained MLP model.
          </p>
        </div>

        <span className="workspace-tag">MLP Model</span>
      </div>

      <form className="uploader-card flood-form" onSubmit={handleSubmit}>
        <div className="flood-form-heading">
          <h3>Geographical Features</h3>
          <p>Provide the five input features required by the model.</p>
        </div>

        <div className="flood-input-grid">
          <label className="flood-field">
            <span>Elevation (metres)</span>
            <input
              type="number"
              min="-500"
              max="9000"
              step="any"
              required
              value={form.elevation}
              onChange={(e) => handleChange("elevation", e.target.value)}
              placeholder="e.g. 85.77"
              disabled={isSubmitting}
            />
            <small>Height above sea level (-500 to 9000 m).</small>
          </label>

          <label className="flood-field">
            <span>Slope (degrees)</span>
            <input
              type="number"
              min="0"
              max="90"
              step="any"
              required
              value={form.slope}
              onChange={(e) => handleChange("slope", e.target.value)}
              placeholder="e.g. 0.2"
              disabled={isSubmitting}
            />
            <small>Terrain steepness (0 to 90 degrees).</small>
          </label>

          <label className="flood-field">
            <span>Water Occurrence (%)</span>
            <input
              type="number"
              min="0"
              max="100"
              step="any"
              required
              value={form.water_occurrence}
              onChange={(e) => handleChange("water_occurrence", e.target.value)}
              placeholder="0 to 100"
              disabled={isSubmitting}
            />
            <small>Historical water occurrence.</small>
          </label>

          <label className="flood-field">
            <span>Land Cover</span>
            <select
              required
              value={form.landcover}
              onChange={(e) => handleChange("landcover", e.target.value)}
              disabled={isSubmitting}
            >
              <option value="">Select land cover</option>
              {LAND_COVER_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label} ({option.value})
                </option>
              ))}
            </select>
            <small>ESA WorldCover class code.</small>
          </label>

          <label className="flood-field">
            <span>Flow Accumulation</span>
            <input
              type="number"
              min="0"
              step="any"
              required
              value={form.flow_accumulation}
              onChange={(e) =>
                handleChange("flow_accumulation", e.target.value)
              }
              placeholder="e.g. 1.0"
              disabled={isSubmitting}
            />
            <small>Upstream flow accumulation (typical range 0 to 2.5).</small>
          </label>
        </div>

        <div className="action-row">
          <button
            type="submit"
            className="btn-primary"
            disabled={isSubmitting}
          >
            {isSubmitting ? "Assessing..." : "Run Flood Assessment"}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleClear}
            disabled={isSubmitting}
          >
            Clear
          </button>
        </div>
      </form>

      {error && (
        <div className="alert-error" role="alert">
          <strong>Assessment Error:</strong> {error}
        </div>
      )}

      {result && (
        <section className="report-grid" aria-live="polite">
          <article className="panel full-span">
            <div className="panel-header">
              <h2>Flood Susceptibility Result</h2>
              <span className="workspace-tag">MLP Output</span>
            </div>

            <p className="predicted-class">{result.prediction}</p>

            <div className="flood-score">
              <div className="topk-meta">
                <span>Model score</span>
                <strong>{scorePercent}%</strong>
              </div>

              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${scorePercent}%` }}
                />
              </div>
            </div>

            <p className="muted-label">
              This is the model&apos;s sigmoid output, not a calibrated
              real-world flood probability. The classification uses the 0.5
              threshold.
            </p>
          </article>
        </section>
      )}
    </div>
  );
}
