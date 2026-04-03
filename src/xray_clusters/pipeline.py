import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from .config import DEFAULT_CATALOG_PATH, DEFAULT_IMAGE_PATH, FINAL_RESULTS_DIR

if TYPE_CHECKING:
    from .preprocessing import Preprocessor

DEFAULT_CONV_LAYERS = [
    {"filters": 32, "kernel_size": (5, 5), "padding": "same", "activation": "relu", "pool": False, "batchnorm": False},
    {"filters": 32, "kernel_size": (2, 2), "padding": "same", "activation": "relu", "pool": False, "batchnorm": False},
    {"filters": 128, "kernel_size": (2, 2), "padding": "same", "activation": "relu", "pool": False, "batchnorm": True},
]

DEFAULT_FNN_LAYERS = [
    {"units": 64, "activation": "relu", "dropout": True, "dropout_rate": 0.4509, "batchnorm": False},
    {"units": 256, "activation": "relu", "dropout": True, "dropout_rate": 0.4036, "batchnorm": False},
]

DEFAULT_HEAD_LAYERS = [
    {"units": 256, "activation": "relu", "dropout": False, "batchnorm": False},
]


def prepare_inputs(dataset: "Preprocessor", extra_features: list[str]) -> tuple[dict[str, object], object, dict[str, tuple]]:
    """Build image and auxiliary-feature inputs for a dataset split."""
    x_values, y_values = dataset.get_xy("mass")
    inputs = {"image_input": x_values}
    aux_shapes: dict[str, tuple] = {}

    for feature in extra_features:
        feature_values = dataset.get_feature(feature, as_column=True)
        inputs[f"{feature}_input"] = feature_values
        aux_shapes[feature] = feature_values.shape[1:]

    return inputs, y_values, aux_shapes


def resolve_results_dir(output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    return output_path if output_path.is_absolute() else FINAL_RESULTS_DIR / output_path


def run_training_pipeline(
    extra_features: list[str],
    output_dir: str | Path,
    augment_images: bool = False,
    image_path: str | Path = DEFAULT_IMAGE_PATH,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> None:
    from .data_loader import Loader
    from .models import ModelFactory
    from .preprocessing import Preprocessor
    from .training import Trainer

    loader = Loader(image_path, catalog_path)
    images, features = loader.get_data()

    prep = Preprocessor(images, features)
    prep.normalize_images(mode="per_image")
    prep.normalize_feature("mass")
    for feature in extra_features:
        prep.normalize_feature(feature)

    train_set, val_set, test_set = prep.split()
    if augment_images:
        train_set.augment_images()

    inputs_train, y_train, aux_shapes = prepare_inputs(train_set, extra_features)
    inputs_val, y_val, _ = prepare_inputs(val_set, extra_features)
    inputs_test, y_test, _ = prepare_inputs(test_set, extra_features)

    output_path = Path(output_dir)
    model = ModelFactory.build_cnn(
        image_shape=train_set.images.shape[1:],
        conv_config_layers=DEFAULT_CONV_LAYERS,
        fnn_config_layers=DEFAULT_FNN_LAYERS,
        output_dir=str(output_path),
        head_config_layers=DEFAULT_HEAD_LAYERS,
        aux_input_shapes=aux_shapes or None,
    )

    trainer = Trainer(model, str(output_path))
    trainer.compile(optimizer="adam", loss=Trainer.loss_nll, metrics=[Trainer.mse_mean])
    history = trainer.train(
        inputs_train,
        y_train,
        inputs_val,
        y_val,
        batch_size=64,
        epochs=100,
        patience=20,
    )

    _, test_mse = trainer.evaluate(inputs_test, y_test)
    predictions = trainer.predict(inputs_test)

    print(f"\nFinal test MSE: {test_mse:.4f}")

    model.save(output_path / "model.keras")
    Trainer.plot_training_curves(history, str(output_path))
    Trainer.plot_predictions(predictions, y_test, str(output_path), prep=prep)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a CNN on x-ray cluster images, optionally with extra scalar features.",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=[],
        help="List of extra scalar features to include alongside the image.",
    )
    parser.add_argument(
        "--out-dir",
        default="model_results",
        help="Directory name under final_results/ where model artifacts will be saved.",
    )
    parser.add_argument(
        "--augment-images",
        action="store_true",
        help="Apply image augmentation to training images.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_training_pipeline(
        extra_features=args.features,
        augment_images=args.augment_images,
        output_dir=resolve_results_dir(args.out_dir),
    )


if __name__ == "__main__":
    main()
