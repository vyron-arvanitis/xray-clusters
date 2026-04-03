import numpy as np
from keras import Sequential
from keras.layers import RandomCrop, RandomFlip, RandomRotation, RandomZoom, Resizing
from sklearn.model_selection import train_test_split


class Preprocessor:
    """Preprocess image tensors and scalar features for model training."""

    def __init__(self, images, features: dict):
        self.images = np.array(images, dtype=np.float32)
        self.features = {name: np.array(values, dtype=np.float32) for name, values in features.items()}
        self.feature_stats = {}

    def get_feature(self, name: str, as_column: bool = False):
        arr = self.features[name]
        if as_column and arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def normalize_feature(self, name: str):
        feat = self.get_feature(name)
        mean = np.mean(feat)
        std = np.std(feat)

        self.features[name] = (feat - mean) / (std + 1e-8)
        self.feature_stats[name] = {"mean": mean, "std": std}
        return self.features[name]

    def denormalize_feature(self, name: str, arr_norm):
        stats = self.feature_stats[name]
        mean = stats["mean"]
        std = stats["std"]
        return arr_norm * (std + 1e-8) + mean

    def normalize_images(self, mode: str = "per_image"):
        match mode:
            case "per_image":
                img_mean = self.images.mean(axis=(1, 2, 3), keepdims=True)
                img_std = self.images.std(axis=(1, 2, 3), keepdims=True)
            case "per_channel":
                img_mean = self.images.mean(axis=(1, 2), keepdims=True)
                img_std = self.images.std(axis=(1, 2), keepdims=True)
            case _:
                raise ValueError("Invalid mode. Use 'per_image' or 'per_channel'.")

        self.images = (self.images - img_mean) / (img_std + 1e-8)
        return self.images

    def split(self, test_size=0.15, val_size=0.15, random_state=42):
        indices = np.arange(len(self.images))
        train_val_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state)

        val_relative_size = val_size / (1 - test_size)
        train_idx, val_idx = train_test_split(train_val_idx, test_size=val_relative_size, random_state=random_state)

        def new_instance(idx):
            instance = Preprocessor(
                images=self.images[idx],
                features={name: values[idx] for name, values in self.features.items()},
            )
            instance.feature_stats = self.feature_stats.copy()
            return instance

        return new_instance(train_idx), new_instance(val_idx), new_instance(test_idx)

    def get_xy(self, target_feature_name: str):
        return self.images, self.get_feature(target_feature_name)

    def augment_images(self, batch_size=128):
        keras_augmentor = Sequential(
            [
                RandomFlip("horizontal_and_vertical"),
                RandomRotation(0.1),
                RandomZoom(0.1),
                RandomCrop(45, 45),
                Resizing(50, 50),
            ]
        )

        augmented = []
        for index in range(0, len(self.images), batch_size):
            batch = self.images[index : index + batch_size]
            aug_batch = keras_augmentor(batch, training=True).numpy()
            augmented.append(aug_batch)

        self.images = np.concatenate(augmented, axis=0)
        return self.images
