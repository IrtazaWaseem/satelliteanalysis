import { useEffect, useState } from "react";

import {
  regenerateReport,
  type GeospatialReportResponse,
  type TerrainAnalysisResponse,
} from "../schemas/terrainRisk";

interface AnalysisReportProps {
  data: TerrainAnalysisResponse;
}

const TONE_OPTIONS = [
  "Technical Analyst",
  "Executive Brief",
  "Simple Summary",
];

const FOCUS_OPTIONS = [
  "General Overview",
  "Flood Risk",
  "Urban Infrastructure",
  "Vegetation & Agriculture",
];

function buildMarkdownReport(
  data: TerrainAnalysisResponse,
  report: GeospatialReportResponse
): string {
  const confPct = (data.land_cover.confidence * 100).toFixed(1);
  const edgePct = (data.cv_metrics.edge_density * 100).toFixed(2);
  return [
    "# Satellite Image Intelligence Report",
    "",
    `- **Land Cover (EuroSAT CNN):** ${data.land_cover.predicted_class} (${confPct}% confidence)`,
    `- **BLIP Caption:** ${report.blip_caption}`,
    `- **ViT Verification:** ${report.vit_verification.top_label} (${report.vit_verification.status})`,
    `- **Model Used:** ${report.llm_model_used} (${report.generation_mode})`,
    `- **Tone / Focus:** ${report.tone} / ${report.focus_area}`,
    "",
    "## Extracted OpenCV Metrics",
    `- Blue-Pixel Water Proxy: ${data.cv_metrics.water_pct.toFixed(2)}%`,
    `- Green-Pixel Vegetation Proxy: ${data.cv_metrics.vegetation_pct.toFixed(2)}%`,
    `- Canny Edge Density: ${edgePct}%`,
    `- Sobel Magnitude (Mean): ${data.cv_metrics.sobel_magnitude_mean.toFixed(2)}`,
    `- Vertical Texture Gradient: ${data.cv_metrics.vertical_texture_gradient.toFixed(2)}`,
    "",
    "## 1. Executive Summary",
    report.sections.executive_summary,
    "",
    "## 2. Land Cover Analysis",
    report.sections.land_cover_notes,
    "",
    "## 3. Water & Road Infrastructure",
    report.sections.water_and_roads,
    "",
    "## 4. Risk Advisory",
    report.sections.risk_advisory,
    "",
  ].join("\n");
}

function triggerDownload(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function AnalysisReport({ data }: AnalysisReportProps) {
  const { land_cover, cv_metrics, cv_visuals } = data;
  const confidencePercent = (land_cover.confidence * 100).toFixed(1);

  const [report, setReport] = useState<GeospatialReportResponse>(
    data.intelligence_report
  );
  const [tone, setTone] = useState(data.intelligence_report.tone);
  const [focusArea, setFocusArea] = useState(
    data.intelligence_report.focus_area
  );
  const [isRegenerating, setIsRegenerating] = useState(false);
  const [regenError, setRegenError] = useState<string | null>(null);

  useEffect(() => {
    setReport(data.intelligence_report);
    setTone(data.intelligence_report.tone);
    setFocusArea(data.intelligence_report.focus_area);
    setRegenError(null);
  }, [data]);

  async function handleRegenerate() {
    setIsRegenerating(true);
    setRegenError(null);

    try {
      const updated = await regenerateReport({
        land_cover,
        cv_metrics,
        blip_caption: report.blip_caption,
        vit_verification: report.vit_verification,
        tone,
        focus_area: focusArea,
      });
      setReport(updated);
    } catch (err) {
      setRegenError(
        err instanceof Error ? err.message : "Failed to regenerate report."
      );
    } finally {
      setIsRegenerating(false);
    }
  }

  function handleDownloadMarkdown() {
    const md = buildMarkdownReport(data, report);
    const slug = land_cover.predicted_class.toLowerCase();
    triggerDownload(
      md,
      `satellite_report_${slug}.md`,
      "text/markdown;charset=utf-8"
    );
  }

  function handleDownloadJson() {
    const payload = {
      land_cover,
      cv_metrics,
      intelligence_report: report,
    };
    const slug = land_cover.predicted_class.toLowerCase();
    triggerDownload(
      JSON.stringify(payload, null, 2),
      `satellite_report_${slug}.json`,
      "application/json;charset=utf-8"
    );
  }

  const visualStages = [
    {
      step: "01",
      title: "Blue-Pixel Mask (Water Proxy)",
      caption: `HSV blue/cyan color proxy (${cv_metrics.water_pct.toFixed(2)}% coverage)`,
      src: cv_visuals.water_mask,
    },
    {
      step: "02",
      title: "Green-Pixel Mask (Vegetation Proxy)",
      caption: `HSV green foliage color proxy (${cv_metrics.vegetation_pct.toFixed(2)}% coverage)`,
      src: cv_visuals.vegetation_mask,
    },
    {
      step: "03",
      title: "3×3 Sharpened Filter",
      caption: "Gaussian denoising + 3×3 high-pass sharpening kernel",
      src: cv_visuals.sharpened,
    },
    {
      step: "04",
      title: "Sobel Magnitude",
      caption: `X/Y gradient magnitude (mean: ${cv_metrics.sobel_magnitude_mean.toFixed(2)})`,
      src: cv_visuals.sobel_magnitude,
    },
    {
      step: "05",
      title: "Canny Edges",
      caption: `Denoised structure edges (density: ${(cv_metrics.edge_density * 100).toFixed(2)}%)`,
      src: cv_visuals.canny_edges,
    },
    {
      step: "06",
      title: "Perspective Warp Demo",
      caption: "Simulated oblique-tilt rectification via 4-point warpPerspective",
      src: cv_visuals.perspective_warped,
    },
  ];

  const reportBlocks = [
    {
      num: "01",
      title: "Executive Summary",
      text: report.sections.executive_summary,
    },
    {
      num: "02",
      title: "Land Cover Analysis",
      text: report.sections.land_cover_notes,
    },
    {
      num: "03",
      title: "Water & Road Infrastructure",
      text: report.sections.water_and_roads,
    },
    {
      num: "04",
      title: "Risk Advisory",
      text: report.sections.risk_advisory,
    },
  ];

  return (
    <section
      className="report-grid"
      aria-label="Satellite image analysis results"
    >
      {/* Vision-Language caption + ViT cross-check */}
      <article className="panel">
        <div className="panel-header">
          <h2>Vision-Language Context</h2>
          <span className="pill">RGB Tile</span>
        </div>

        <p className="blip-caption-box">
          <strong>BLIP Caption:</strong> {report.blip_caption}
        </p>

        <div className="vit-row">
          <span className="muted-label">ViT Scene Check:</span>
          <span
            className={`vit-badge vit-badge--${report.vit_verification.status}`}
          >
            {report.vit_verification.top_label}
            {report.vit_verification.status !== "skipped"
              ? ` (${(report.vit_verification.confidence * 100).toFixed(1)}%) • ${report.vit_verification.status}`
              : ""}
          </span>
        </div>
      </article>

      {/* EuroSAT land-cover classification */}
      <article className="panel">
        <div className="panel-header">
          <h2>Land Cover (EuroSAT)</h2>
          <span className="pill">{confidencePercent}% confidence</span>
        </div>

        <p className="predicted-class">{land_cover.predicted_class}</p>

        <div className="topk-list">
          <h3 className="subheading">Top Predictions</h3>
          {land_cover.top_k.map((item) => {
            const pct = (item.probability * 100).toFixed(1);
            return (
              <div key={item.label} className="topk-row">
                <div className="topk-meta">
                  <span>{item.label}</span>
                  <span>{pct}%</span>
                </div>
                <div className="progress-track compact" aria-hidden="true">
                  <div
                    className="progress-fill secondary"
                    style={{
                      width: `${Math.min(100, Math.max(0, item.probability * 100))}%`,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </article>

      {/* Classical computer-vision metrics */}
      <article className="panel full-span">
        <div className="panel-header">
          <h2>Visual Image Metrics</h2>
          <span className="muted-label">OpenCV Features (256 px Normalized)</span>
        </div>

        <div className="cv-metrics-grid cv-metrics-grid--expanded">
          <div className="cv-stat">
            <span className="cv-label">Water Proxy (Blue HSV)</span>
            <span className="cv-value">{cv_metrics.water_pct.toFixed(2)}%</span>
          </div>

          <div className="cv-stat">
            <span className="cv-label">Vegetation Proxy (Green HSV)</span>
            <span className="cv-value">
              {cv_metrics.vegetation_pct.toFixed(2)}%
            </span>
          </div>

          <div className="cv-stat">
            <span className="cv-label">Edge Density</span>
            <span className="cv-value">
              {(cv_metrics.edge_density * 100).toFixed(2)}%
            </span>
          </div>

          <div className="cv-stat">
            <span className="cv-label">Sobel Magnitude (Mean)</span>
            <span className="cv-value">
              {cv_metrics.sobel_magnitude_mean.toFixed(2)}
            </span>
          </div>

          <div className="cv-stat">
            <span className="cv-label">Vertical Texture Gradient</span>
            <span className="cv-value">
              {cv_metrics.vertical_texture_gradient.toFixed(2)}
            </span>
          </div>
        </div>
      </article>

      {/* 4-section LLM intelligence report */}
      <article className="panel full-span">
        <div className="panel-header">
          <div>
            <h2>Geospatial Intelligence Report</h2>
            <span className="muted-label">
              Engine: <strong>{report.llm_model_used}</strong> (
              {report.generation_mode})
            </span>
          </div>
          <span className="workspace-tag">BLIP • ViT • LLM</span>
        </div>

        <div className="report-controls">
          <label className="report-select-field">
            <span>Tone</span>
            <select
              value={tone}
              onChange={(e) => setTone(e.target.value)}
              disabled={isRegenerating}
            >
              {TONE_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </label>

          <label className="report-select-field">
            <span>Focus Area</span>
            <select
              value={focusArea}
              onChange={(e) => setFocusArea(e.target.value)}
              disabled={isRegenerating}
            >
              {FOCUS_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </label>

          <div className="report-actions">
            <button
              type="button"
              className="btn-primary"
              onClick={handleRegenerate}
              disabled={isRegenerating}
            >
              {isRegenerating ? "Regenerating..." : "Regenerate Report"}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleDownloadMarkdown}
            >
              Download .md
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleDownloadJson}
            >
              Download .json
            </button>
          </div>
        </div>

        {regenError && (
          <div className="alert-error" role="alert">
            <strong>Report Error:</strong> {regenError}
          </div>
        )}

        <div className="intel-sections-grid">
          {reportBlocks.map((block) => (
            <section key={block.num} className="intel-card">
              <div className="cv-stage-header">
                <span className="cv-stage-badge">{block.num}</span>
                <strong>{block.title}</strong>
              </div>
              <p>{block.text}</p>
            </section>
          ))}
        </div>
      </article>

      {/* 6-stage OpenCV visual pipeline */}
      <article className="panel full-span">
        <div className="panel-header">
          <h2>6-Stage OpenCV Visual Pipeline</h2>
          <span className="workspace-tag">Masks • Filter • Edges • Warp</span>
        </div>

        <div className="cv-visuals-grid">
          {visualStages.map((stage) => (
            <figure key={stage.step} className="cv-stage-card">
              <div className="cv-stage-header">
                <span className="cv-stage-badge">{stage.step}</span>
                <strong>{stage.title}</strong>
              </div>
              <div className="cv-stage-frame">
                <img
                  src={stage.src}
                  alt={`${stage.title} output`}
                  className="cv-stage-img"
                />
              </div>
              <figcaption className="cv-stage-caption">
                {stage.caption}
              </figcaption>
            </figure>
          ))}
        </div>
      </article>
    </section>
  );
}
