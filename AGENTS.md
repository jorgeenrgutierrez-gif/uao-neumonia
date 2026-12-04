# AGENTS.md

Pneumonia X-ray classifier (Tkinter + TensorFlow/Keras + Grad-CAM). Modular refactor of a
monolith; observable behavior must stay identical (labels, preprocessing, `historial.csv` format).

## Commands

`uv` is mandatory; `pip`/`requirements.txt` are prohibited (gitignored) by course rules.

- `make install` → `uv sync --frozen` (Python 3.13 from `.python-version`, exact `uv.lock`).
- `make check` → runs in this order: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`. Must be green before any PR.
- Single test: `uv run pytest tests/test_read_img.py::test_name -q`.
- Run app: `make run` → `uv run python -m src.ui` (downloads model first if missing).
- `make model` → `uv run python scripts/download_model.py`; `make lint` / `make format` / `make clean`.

## Architecture rules (enforced by tests)

- `src/` must contain exactly six modules: `load_model`, `read_img`, `preprocess_img`, `grad_cam`, `integrator`, `ui`. `tests/test_architecture.py` fails if this set changes — add tests, not top-level modules.
- `src/ui.py` may import **only** `src.integrator` from the project. Never import TensorFlow, Keras, or `load_model` there; the architecture test parses its AST.
- Flow: `ui` → `integrator` (facade) → `read_img` / `preprocess_img` / `load_model` / `grad_cam`.
- Import style is `from src import integrator`; run from the repo root (`pytest` sets `pythonpath = ["."]`).
- `grad_cam.grad_cam()` takes an already-loaded model (dependency inversion, testable with `tiny_model`) and targets layer `conv10_thisone` (model-specific). It uses `tf.GradientTape`, not TF1 `K.gradients`.
- `load_model.load_model()` is `lru_cache`d and lazily imports `keras`; tests must call `load_model.load_model.cache_clear()` (see `tests/test_load_model.py`).
- Raster reads must not use `cv2.imread` (fails on non-ASCII Windows paths like `GESTIÓN`); use `np.fromfile` + `cv2.imdecode`. OpenCV is `opencv-python-headless` (no GUI).

## Model and data

- `models/conv_MLP_84.h5` (118 MB) is not committed. `scripts/download_model.py` fetches it from the GitHub Release and verifies SHA-256; override path with `NEUMONIA_MODEL_PATH`.
- Missing model → clear `FileNotFoundError`; `tests/test_end_to_end.py` skips when the `.h5` is absent (e.g. CI).
- `data/` and `models/` are gitignored except `.gitkeep`. Never commit `*.h5`, `*.dcm`, `*.zip`, `historial.csv`, or `Reporte*.pdf` (patient data).

## Testing quirks

- `tests/conftest.py` builds synthetic DICOM/JPEG in `tmp_path` and a minimal `tiny_model`; do not add real patient images.
- UI tests need a display and skip when none is available. On headless Linux use `xvfb-run -a make check`.
- UI/integrator/Grad-CAM tests use monkeypatched doubles and `tiny_model`, so no real model is needed.
- Follow the existing AAA (Arrange/Act/Assert) test style with Spanish comments.

## Conventions

- Ruff: line length 100, rules `E,F,I,B,UP,SIM`; target Python 3.13.
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`, `ci:`). Gitflow: branch `feature/<topic>` from `develop`, merge via reviewed PR to `develop`;
  `main` is the delivered version.
- Keep Makefile recipes invoking only `uv` (no `rm`/`cp`/`grep`/`awk`) so they work on Windows, macOS and Linux; `.gitattributes` forces LF (CRLF breaks `make`).
- Code comments/docstrings are in Spanish; match that style when editing.
