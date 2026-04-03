import argparse
import pickle
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xray_clusters.config import DEFAULT_CATALOG_PATH, DEFAULT_IMAGE_PATH


COLUMN_LABELS = {
    "SRC_ID_IN": "Input Source ID",
    "RA": "Right Ascension (RA)",
    "DEC": "Declination (Dec)",
    "z": "Redshift (z)",
    "kT": "X-ray Temperature (keV)",
    "dL": "Luminosity Distance (cm)",
    "Lx_soft": "X-ray Luminosity (soft band)",
    "Lx_soft_2R500": "X-ray Luminosity (soft, 2xR500)",
    "Fx_soft": "X-ray Flux (soft band)",
    "Fx_soft_2R500": "X-ray Flux (soft, 2xR500)",
    "M500c": "Cluster Mass $M_{500c}$ [$M_\\odot$]",
    "R500c_arcmin": "R500 (arcmin)",
    "R500c_kpc": "R500 (kpc)",
    "pid": "Halo ID (pid)",
    "Mvir": "Virial Mass $M_{vir}$ [$M_\\odot$]",
    "Rvir": "Virial Radius $R_{vir}$ [kpc]",
    "Xoff": "Cluster Offset $X_{off}$",
    "b_to_a_500c": "Ellipticity $b/a$ at R500",
    "ID_SRC_OUT": "Detected Source ID",
    "RA_eSASS": "RA (eSASS Detection)",
    "DEC_eSASS": "Dec (eSASS Detection)",
    "RADEC_ERR": "Position Error (arcsec)",
    "EXT": "Extent (arcsec)",
    "EXT_ERR": "Extent Error",
    "EXT_LIKE": "Extent Likelihood",
    "ML_RATE": "Maximum Likelihood Rate",
    "ML_RATE_ERR": "Rate Error",
    "DET_LIKE": "Detection Likelihood",
    "ML_BKG": "Background Count Rate",
    "ML_EXP": "Exposure (s)",
    "input_SRC_ID": "Original Source ID",
    "Nreal": "Number of Realizations",
    "CLU_X": "Image X Position",
    "CLU_Y": "Image Y Position",
}


def inspect_image_pickle(image_path: Path) -> None:
    with open(image_path, "rb") as handle:
        data = pickle.load(handle)

    print(type(data))
    print(data.keys())
    for key, value in data.items():
        print(f"{key}: type={type(value)}, len={len(value)}")

    print(type(data["cluster"][0]))
    print(type(data["gsm_3dImgs"][0]))
    print(len(data["gsm_3dImgs"][0]))


def plot_catalog_columns(catalog_path: Path, output_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_feather(catalog_path)
    print(df.columns)
    print(df.head())

    output_dir.mkdir(parents=True, exist_ok=True)
    for column, label in COLUMN_LABELS.items():
        plt.figure()
        plt.hist(df[column], bins=30)
        plt.xlabel(label)
        plt.ylabel("Number of Clusters")
        plt.title(f"Distribution of {label}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / f"{column}_hist.png")
        print(f"Saved {column}_hist.png")
        plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the training dataset and generate column histograms.")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH), help="Path to the pickled image cube file.")
    parser.add_argument("--catalog-path", default=str(DEFAULT_CATALOG_PATH), help="Path to the catalog feather file.")
    parser.add_argument("--out-dir", default="all_plots", help="Directory where histogram plots will be saved.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    inspect_image_pickle(Path(args.image_path))
    plot_catalog_columns(Path(args.catalog_path), PROJECT_ROOT / args.out_dir)


if __name__ == "__main__":
    main()
