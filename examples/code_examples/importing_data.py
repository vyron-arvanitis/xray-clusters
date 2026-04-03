from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xray_clusters.data_loader import Loader


def get_data(image_path, catalog_path):
    """Small example wrapper around the project data loader."""
    loader = Loader(image_path=image_path, catalog_path=catalog_path)
    return loader.get_data()


# Example:
# images, labels = get_data(
#     PROJECT_ROOT / "physics_data" / "eFEDS_01to18-3dImgs-7946clus-300pix-50pix-ext_det_thr.pickle",
#     PROJECT_ROOT / "physics_data" / "eFEDS_mock_clusters_catalog_01to18-ext_det_thr.f",
# )
