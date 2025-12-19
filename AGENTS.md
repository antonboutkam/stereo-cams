# Repository Guidelines

## Project Structure & Module Organization
- `stereo_live_rectangles.py`: main runtime; opens two cameras, rectifies with `calibration/stereo_calib.npz`, renders rectangles and depth on-screen.
- `calibration/`: capture (`1_capture_images.py`), calibration (`2_calibrate_with_images.py`), and stored assets (`calib/left`, `calib/right`, `stereo_calib.npz`). Keep new chessboard sets small to avoid bloating the repo.
- `old/`: legacy experiments and helper scripts; use for reference, not as the primary entry point.
- `activate-env.sh`: convenience activator for the bundled `venv/`. Do not edit or commit changes inside `venv/`.

## Build, Test, and Development Commands
- Activate env: `source activate-env.sh`.
- Capture calibration pairs: `python calibration/1_capture_images.py` (auto-captures every few seconds; press `s` to force a capture; `q` to stop). Images land in `calibration/calib`.
- Generate calibration: `python calibration/2_calibrate_with_images.py` writes `calibration/stereo_calib.npz` (enforces 640x480).
- Run live depth + rectangle overlay: `python stereo_live_rectangles.py` (expects two V4L2 cameras at `CAM_L`/`CAM_R` indices in the script).

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation; prefer `snake_case` for functions/variables, `UPPER_SNAKE_CASE` for module-level constants.
- Keep functions small and add brief docstrings or inline comments only where logic is non-obvious (e.g., image processing heuristics).
- Use explicit shapes and units in variable names (`img_size_px`, `square_size_m`); keep magic numbers centralized near the top of each script.

## Testing Guidelines
- No automated test suite yet; rely on reproducible manual checks: run calibration scripts on a chessboard, then verify `stereo_live_rectangles.py` shows stable disparity without “Depth … invalid” spam.
- When adding processing utilities, prefer pure functions that can be covered by `pytest` and sample frames from `calibration/calib`. Name new tests `test_<feature>.py` and keep fixtures small (cropped PNG/JPG) to avoid repo bloat.

## Commit & Pull Request Guidelines
- Use imperative, concise commit titles (`Add ROI mask for rectified frames`). Include short context in the body (camera IDs, resolution, hardware notes).
- In PRs, describe the scenario tested (camera models, lighting), attach screenshots of on-screen overlays if visuals changed, and link any tracked issues.
- Keep binary additions minimal; if you must add calibration data, trim to the minimal set that demonstrates the issue.

## Configuration & Operational Tips
- Update `CAM_L`, `CAM_R`, `IMG_SIZE`, and checkerboard settings in scripts to match hardware; ensure capture and calibration resolutions stay aligned.
- GPU path auto-enables if OpenCV CUDA is present; confirm runtime prints “Using GPU StereoSGM” before assuming acceleration.
