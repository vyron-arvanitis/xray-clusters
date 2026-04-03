import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import DEFAULT_CATALOG_PATH, DEFAULT_IMAGE_PATH, OPTUNA_RESULTS_DIR
from .pipeline import prepare_inputs

if TYPE_CHECKING:
    import optuna

CHECKPOINT_EVERY = 10


def save_checkpoint(study, output_dir: str | Path) -> None:
    """Persist trial results to CSV."""
    df = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    df.to_csv(Path(output_dir) / "optuna_checkpoint.csv", index=False)
    print(f"[Checkpoint] Saved CSV after {len(study.trials)} trials.")


def objective(
    trial,
    output_dir: str | Path,
    image_path: str | Path = DEFAULT_IMAGE_PATH,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> float:
    try:
        from keras.optimizers import Adam

        from .data_loader import Loader
        from .models import ModelFactory
        from .preprocessing import Preprocessor
        from .training import Trainer

        loader = Loader(image_path, catalog_path)
        images, features = loader.get_data()

        possible_feature_sets = [
            [],
            ["redshift"],
            ["kT"],
            ["Lx_soft"],
            ["redshift", "kT"],
            ["redshift", "Lx_soft"],
            ["kT", "Lx_soft"],
            ["redshift", "kT", "Lx_soft"],
        ]
        extra_features = trial.suggest_categorical("extra_features", possible_feature_sets)

        prep = Preprocessor(images, features)
        prep.normalize_images(mode="per_image")
        prep.normalize_feature("mass")
        for feature in extra_features:
            prep.normalize_feature(feature)

        train_set, val_set, _ = prep.split()
        inputs_train, y_train, aux_shapes = prepare_inputs(train_set, extra_features)
        inputs_val, y_val, _ = prepare_inputs(val_set, extra_features)

        conv_config = []
        for index in range(trial.suggest_int("n_conv_layers", 2, 4)):
            kernel_options = [(10, 10), (5, 5), (3, 3)] if index == 0 else [(5, 5), (3, 3), (2, 2)]
            conv_config.append(
                {
                    "filters": trial.suggest_categorical(f"filters_{index}", [16, 32, 64, 128]),
                    "kernel_size": trial.suggest_categorical(f"kernel_{index}", kernel_options),
                    "pool": trial.suggest_categorical(f"pool_{index}", [True, False]),
                    "batchnorm": trial.suggest_categorical(f"bn_{index}", [True, False]),
                }
            )

        fnn_config = []
        for index in range(trial.suggest_int("n_fnn_layers", 1, 2)):
            layer = {
                "units": trial.suggest_categorical(f"fnn_units_{index}", [64, 128, 256]),
                "batchnorm": trial.suggest_categorical(f"fnn_bn_{index}", [True, False]),
                "dropout": trial.suggest_categorical(f"fnn_dropout_{index}", [True, False]),
            }
            if layer["dropout"]:
                layer["dropout_rate"] = trial.suggest_float(f"fnn_dropout_rate_{index}", 0.2, 0.5)
            fnn_config.append(layer)

        head_config = []
        for index in range(trial.suggest_int("n_head_layers", 1, 2)):
            layer = {
                "units": trial.suggest_categorical(f"head_units_{index}", [64, 128, 256]),
                "batchnorm": trial.suggest_categorical(f"head_bn_{index}", [True, False]),
                "dropout": trial.suggest_categorical(f"head_dropout_{index}", [True, False]),
            }
            if layer["dropout"]:
                layer["dropout_rate"] = trial.suggest_float(f"head_dropout_rate_{index}", 0.2, 0.5)
            head_config.append(layer)

        learning_rate = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        if trial.suggest_categorical("use_augmentation", [True, False]):
            train_set.augment_images()

        output_path = Path(output_dir)
        model = ModelFactory.build_cnn(
            image_shape=train_set.images.shape[1:],
            conv_config_layers=conv_config,
            fnn_config_layers=fnn_config,
            head_config_layers=head_config,
            aux_input_shapes=aux_shapes or None,
            output_dir=str(output_path),
            output_units=2,
        )

        trainer = Trainer(model, str(output_path / "tmp"))
        trainer.compile(optimizer=Adam(learning_rate), loss=Trainer.loss_nll, metrics=[Trainer.mse_mean])
        history = trainer.train(
            inputs_train,
            y_train,
            inputs_val,
            y_val,
            batch_size=64,
            epochs=100,
            patience=20,
        )
        return history.history["val_mse_mean"][-1]
    except Exception as exc:
        print(f"[Trial failed] {exc}")
        return float("inf")


def resolve_results_dir(output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    return output_path if output_path.is_absolute() else OPTUNA_RESULTS_DIR.parent / output_path


def run_optuna_search(out_dir: str | Path, n_trials: int, study_name: str) -> None:
    import optuna
    from optuna.samplers import TPESampler

    output_dir = resolve_results_dir(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    storage_name = f"sqlite:///{output_dir / study_name}.db"

    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    sampler = TPESampler(n_startup_trials=20)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_name,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )

    for _ in range(n_trials):
        study.optimize(lambda trial: objective(trial, output_dir), n_trials=1)
        if len(study.trials) % CHECKPOINT_EVERY == 0:
            save_checkpoint(study, output_dir)

    save_checkpoint(study, output_dir)

    best = study.best_trial
    with open(output_dir / "best_trial.txt", "w", encoding="utf-8") as handle:
        handle.write("Best trial:\n")
        handle.write(f"  Trial number: {best.number}\n")
        handle.write(f"  Validation MSE: {best.value:.4f}\n")
        handle.write("  Hyperparameters:\n")
        for key, value in best.params.items():
            handle.write(f"    {key}: {value}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter optimization.")
    parser.add_argument("--out-dir", default="optuna_results", help="Directory where study artifacts will be saved.")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials to run.")
    parser.add_argument("--study-name", default="cnn_hyperparam_search", help="Name of the Optuna study.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_optuna_search(args.out_dir, args.n_trials, args.study_name)


if __name__ == "__main__":
    main()
