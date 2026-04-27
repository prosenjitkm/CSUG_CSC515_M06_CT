import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGE_PROMPTS = {
    "Indoor Scene": "Select an indoor scene image",
    "Outdoor Scenery": "Select an outdoor scenery image",
    "Close-up Object": "Select a close-up object image",
}


def setup_logger(logs_dir: Path) -> logging.Logger:
    """
    Configure and return the application logger.

    @param logs_dir Directory where the processing log file is stored.
    @return Configured logger instance for console and file logging.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("adaptive_thresholding_single_script")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(logs_dir / "processing.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def validate_image_path(raw_path: str) -> Path:
    """
    Validate and normalize a user-provided image path.

    @param raw_path Raw path text entered by the user.
    @return Absolute resolved path to a valid image file.
    @throws ValueError If the path is empty or has an unsupported extension.
    @throws FileNotFoundError If the file does not exist.
    """
    normalized = raw_path.strip().strip('"').strip("'")
    if not normalized:
        raise ValueError("Path cannot be empty.")

    image_path = Path(normalized)
    if not image_path.is_absolute():
        image_path = Path.cwd() / image_path

    if not image_path.exists():
        raise FileNotFoundError(f"File does not exist: {image_path}")
    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image type: {image_path.suffix}")

    return image_path.resolve()


def choose_file_with_dialog(title: str) -> str:
    """
    Open a file chooser and return the selected image path.

    @param title Window title shown in the file chooser dialog.
    @return Selected file path, or an empty string if nothing is chosen.
    """
    if os.getenv("AT_DISABLE_DIALOG", "0") == "1":
        return ""

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("All Files", "*.*"),
        ],
    )
    root.destroy()
    return selected


def copy_to_resources(image_path: Path, resources_dir: Path, scene_name: str, logger: logging.Logger) -> Path:
    """
    Copy the selected image into the local resources folder.

    @param image_path Source image path chosen by the user.
    @param resources_dir Target resources directory.
    @param scene_name Scene label used in logging context.
    @param logger Logger for copy operations.
    @return Resolved path to the copied file in resources.
    """
    resources_dir.mkdir(parents=True, exist_ok=True)
    source = image_path.resolve()
    destination = resources_dir / source.name

    if destination.exists() and destination.resolve() == source:
        logger.info("Selected file already in resources: %s", destination)
        return destination

    if destination.exists():
        stem = source.stem
        suffix = source.suffix.lower()
        counter = 1
        while destination.exists():
            destination = resources_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    shutil.copy2(source, destination)
    logger.info("Copied selected file to %s", destination)
    return destination.resolve()


def prompt_for_scene_file(scene_name: str, resources_dir: Path, logger: logging.Logger) -> Path:
    """
    Prompt the user to choose one image for a specific scene.

    @param scene_name Scene label (Indoor, Outdoor, Close-up).
    @param resources_dir Directory where selected files are copied.
    @param logger Logger used for prompt and validation feedback.
    @return Resolved path to the selected image in resources.
    """

    while True:
        print(f"\n{IMAGE_PROMPTS[scene_name]}")
        print("A file picker will open. If it is unavailable, paste the file path.")

        selected = ""
        try:
            selected = choose_file_with_dialog(title=scene_name)
        except Exception as exc:
            logger.warning("File dialog unavailable for %s: %s", scene_name, exc)

        if not selected:
            selected = input("Image path: ").strip()

        try:
            validated = validate_image_path(selected)
            logger.info("Selected %s image: %s", scene_name, validated)
            return copy_to_resources(validated, resources_dir, scene_name, logger)
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Invalid %s image input: %s", scene_name, exc)
            print(f"Invalid file: {exc}")
            print("Please add the file first and try again.")


def prompt_for_scene_files(resources_dir: Path, logger: logging.Logger) -> Dict[str, Path]:
    """
    Collect image paths for all required scenes.

    @param resources_dir Directory where selected files are copied.
    @param logger Logger used by child prompt calls.
    @return Mapping from scene name to selected image path.
    """
    print("=" * 70)
    print("Adaptive Thresholding - Single Script Workflow")
    print("You will select 3 files: indoor scene, outdoor scenery, close-up object.")
    print("=" * 70)

    selections: Dict[str, Path] = {}
    for scene_name in ("Indoor Scene", "Outdoor Scenery", "Close-up Object"):
        selections[scene_name] = prompt_for_scene_file(scene_name, resources_dir, logger)
    return selections


def load_color_image(image_path: Path):
    """
    Load an image in color mode using OpenCV.

    @param image_path Path of the image to load.
    @return Loaded BGR image array.
    @throws ValueError If OpenCV cannot decode the file.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")
    return image


def resize_if_needed(image, max_dim: int = 1200):
    """
    Resize an image if either dimension exceeds the configured maximum.

    @param image Input image array.
    @param max_dim Maximum allowed width/height.
    @return Original image or a resized copy preserving aspect ratio.
    """
    height, width = image.shape[:2]
    if width <= max_dim and height <= max_dim:
        return image
    scale = min(max_dim / width, max_dim / height)
    return cv2.resize(image, (int(width * scale), int(height * scale)))


def save_image(path: Path, image, logger: logging.Logger) -> None:
    """
    Save an image to disk and log the output path.

    @param path Destination image path.
    @param image Image array to write.
    @param logger Logger used for output reporting.
    @throws RuntimeError If writing the file fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save image: {path}")
    logger.info("Saved %s", path)


def _to_bgr(image):
    """
    Convert grayscale arrays to 3-channel BGR for consistent stacking.

    @param image Input image array.
    @return BGR image array.
    """
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def create_collage(stages) -> np.ndarray:
    """
    Build a labeled collage from processing stages.

    @param stages Sequence of (label, image) tuples.
    @return Collage image in a 2x4 grid.
    """
    tile_width, tile_height = 360, 240
    prepared_tiles = []

    for label, image in stages:
        # Normalize channels/sizes so all tiles can be stacked safely.
        tile = _to_bgr(image)
        tile = cv2.resize(tile, (tile_width, tile_height), interpolation=cv2.INTER_AREA)

        # Draw a title band for quick report readability.
        cv2.rectangle(tile, (0, 0), (tile_width, 30), (0, 0, 0), thickness=-1)
        cv2.putText(tile, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        prepared_tiles.append(tile)

    while len(prepared_tiles) < 8:
        prepared_tiles.append(np.zeros((tile_height, tile_width, 3), dtype=np.uint8))

    first_row = np.hstack(prepared_tiles[:4])
    second_row = np.hstack(prepared_tiles[4:8])
    return np.vstack([first_row, second_row])


def process_image(image_path: Path, scene_name: str, output_root: Path, logger: logging.Logger) -> dict:
    """
    Run the adaptive-threshold pipeline for one selected scene image.

    @param image_path Path to the scene image in resources.
    @param scene_name Scene label for logging/output folder naming.
    @param output_root Root generated directory.
    @param logger Logger used for progress and output details.
    @return Summary dictionary with scene name and foreground coverage.
    """
    logger.info("Processing %s image from %s", scene_name, image_path)
    image = resize_if_needed(load_color_image(image_path))

    # Preprocess to reduce noise while preserving meaningful edges.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    blurred = cv2.GaussianBlur(denoised, (5, 5), 0)

    # Local thresholding adapts to illumination changes in each region.
    adaptive_thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    comparison = np.hstack([gray, adaptive_thresh])

    base_name = image_path.stem
    scene_slug = scene_name.lower().replace(" ", "_")
    scene_output = output_root / scene_slug

    save_image(scene_output / f"{base_name}_01_original.jpg", image, logger)
    save_image(scene_output / f"{base_name}_02_grayscale.jpg", gray, logger)
    save_image(scene_output / f"{base_name}_03_denoised.jpg", denoised, logger)
    save_image(scene_output / f"{base_name}_04_blurred.jpg", blurred, logger)
    save_image(scene_output / f"{base_name}_05_adaptive_threshold.jpg", adaptive_thresh, logger)
    save_image(scene_output / f"{base_name}_06_final_cleaned.jpg", cleaned, logger)
    save_image(scene_output / f"{base_name}_comparison.jpg", comparison, logger)

    collage = create_collage(
        [
            ("Original", image),
            ("Grayscale", gray),
            ("Denoised", denoised),
            ("Blurred", blurred),
            ("Adaptive Threshold", adaptive_thresh),
            ("Final Cleaned", cleaned),
            ("Comparison", comparison),
        ]
    )
    save_image(scene_output / f"{base_name}_07_collage.jpg", collage, logger)

    coverage = float(np.count_nonzero(adaptive_thresh) / adaptive_thresh.size * 100)
    logger.info(
        "Completed %s | dimensions=%s | intensity=[%d,%d] | foreground=%.2f%%",
        scene_name,
        gray.shape,
        int(gray.min()),
        int(gray.max()),
        coverage,
    )

    return {"scene": scene_name, "coverage_percent": coverage}


def run_batch(scene_files: Dict[str, Path], output_dir: Path, logger: logging.Logger) -> List[dict]:
    """
    Process each selected scene independently and collect summaries.

    @param scene_files Mapping of scene names to selected image paths.
    @param output_dir Root generated directory for all scene outputs.
    @param logger Logger used for per-scene progress and failures.
    @return List of successful per-scene result summaries.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: List[dict] = []
    for scene_name, image_path in scene_files.items():
        try:
            results.append(process_image(image_path=image_path, scene_name=scene_name, output_root=output_dir, logger=logger))
        except Exception as exc:
            logger.exception("Failed to process %s (%s): %s", scene_name, image_path, exc)
    logger.info("Processed %d/%d scenes", len(results), len(scene_files))
    return results


def main() -> int:
    """
    Entry point for the single-file adaptive thresholding workflow.

    @return Process exit code (0 for success).
    """
    project_root = Path(__file__).resolve().parent
    resources_dir = project_root / "resources"
    output_dir = project_root / "generated"
    logs_dir = project_root / "logs"

    logger = setup_logger(logs_dir)
    logger.info("Starting adaptive thresholding workflow")

    scene_files = prompt_for_scene_files(resources_dir=resources_dir, logger=logger)
    results = run_batch(scene_files=scene_files, output_dir=output_dir, logger=logger)

    print("\n" + "=" * 70)
    print("Processing complete.")
    print(f"Results directory: {output_dir}")
    for item in results:
        print(f"- {item['scene']}: foreground {item['coverage_percent']:.2f}%")
    print("=" * 70)

    logger.info("Workflow finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
