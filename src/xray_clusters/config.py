from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "physics_data"
FINAL_RESULTS_DIR = PROJECT_ROOT / "final_results"
OPTUNA_RESULTS_DIR = PROJECT_ROOT / "optuna_results"

DEFAULT_IMAGE_PATH = DATA_DIR / "eFEDS_01to18-3dImgs-7946clus-300pix-50pix-ext_det_thr.pickle"
DEFAULT_CATALOG_PATH = DATA_DIR / "eFEDS_mock_clusters_catalog_01to18-ext_det_thr.f"
