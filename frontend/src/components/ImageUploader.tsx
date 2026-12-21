import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";

interface ImageUploaderProps {
  selectedFile: File | null;
  isSubmitting: boolean;
  onFileSelect: (file: File | null) => void;
  onSubmit: (file: File) => void;
}

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB, matching the backend limit

export function ImageUploader({
  selectedFile,
  isSubmitting,
  onFileSelect,
  onSubmit,
}: ImageUploaderProps) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }

    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);

    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    setLocalError(null);

    const file = e.target.files?.[0] ?? null;

    if (!file) {
      onFileSelect(null);
      return;
    }

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setLocalError("Please choose a PNG, JPG, or WebP satellite/terrain image.");
      onFileSelect(null);
      e.target.value = "";
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setLocalError("Image size must not exceed 10 MB.");
      onFileSelect(null);
      e.target.value = "";
      return;
    }

    onFileSelect(file);
  }

  function handleFormSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();

    if (!selectedFile) {
      setLocalError("Select an image first before running analysis.");
      return;
    }

    setLocalError(null);
    onSubmit(selectedFile);
  }

  function handleClear() {
    setLocalError(null);
    onFileSelect(null);

    const input = document.getElementById(
      "terrain-file-input"
    ) as HTMLInputElement | null;

    if (input) {
      input.value = "";
    }
  }

  return (
    <form onSubmit={handleFormSubmit} className="uploader-card">
      <label htmlFor="terrain-file-input" className="file-dropzone">
        <span className="dropzone-title">
          {selectedFile ? selectedFile.name : "Choose a terrain or satellite tile"}
        </span>
        <span className="dropzone-subtitle">
          Supports PNG, JPG, and WebP (maximum 10 MB)
        </span>

        <input
          id="terrain-file-input"
          type="file"
          accept="image/png,image/jpeg,image/webp"
          onChange={handleFileChange}
          disabled={isSubmitting}
          className="sr-only"
        />
      </label>

      {localError && <p className="inline-error">{localError}</p>}

      {previewUrl && (
        <div className="preview-box">
          <img
            src={previewUrl}
            alt="Selected terrain preview"
            className="preview-img"
          />
        </div>
      )}

      <div className="action-row">
        <button
          type="submit"
          disabled={!selectedFile || isSubmitting}
          className="btn-primary"
        >
          {isSubmitting ? "Analyzing Terrain..." : "Analyze Terrain"}
        </button>

        {selectedFile && !isSubmitting && (
          <button
            type="button"
            onClick={handleClear}
            className="btn-secondary"
          >
            Clear
          </button>
        )}
      </div>
    </form>
  );
}
