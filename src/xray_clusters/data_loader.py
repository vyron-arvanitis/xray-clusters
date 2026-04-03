import numpy as np
import pandas as pd


class Loader:
    """Read image cubes and catalog features from the project datasets."""

    def __init__(self, image_path, catalog_path):
        self.image_path = image_path
        self.catalog_path = catalog_path

    def get_data(self):
        """Return images together with the full feature dictionary."""
        is_efedssim = True
        is_efedsobs = False

        images = pd.read_pickle(self.image_path)

        key_mass = "m500_wl_final" if is_efedsobs else "M500c" if is_efedssim else "HALO_M500c"
        key_redshift = "z_final" if is_efedsobs else "z" if is_efedssim else "redshift_R"

        catalog_df = pd.read_feather(self.catalog_path)
        label_dict = {
            "mass": np.log10(catalog_df[key_mass].values),
            "redshift": catalog_df[key_redshift].values,
            "index": catalog_df.index.values,
        }

        for column in catalog_df.columns:
            if column in label_dict:
                continue
            label_dict[column] = catalog_df[column].values

        return images["gsm_3dImgs"], label_dict
