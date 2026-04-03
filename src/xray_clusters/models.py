import os

import tensorflow as tf
from keras import Input, layers
from keras.models import Model
from tensorflow import keras


class ModelFactory:
    @staticmethod
    def build_cnn(
        image_shape,
        conv_config_layers: list,
        fnn_config_layers: list,
        output_dir: str,
        output_units: int = 2,
        head_config_layers: list[dict] | None = None,
        aux_input_shapes: dict[str, tuple] | None = None,
    ) -> keras.Model:
        """Build a configurable CNN regression model."""
        img_in = Input(shape=image_shape, name="image_input")
        x = img_in

        for cfg in conv_config_layers:
            x = layers.Conv2D(
                filters=cfg["filters"],
                kernel_size=cfg["kernel_size"],
                strides=cfg.get("stride", (1, 1)),
                padding=cfg.get("padding", "valid"),
                activation=cfg.get("activation", "relu"),
            )(x)
            if cfg.get("batchnorm", False):
                x = layers.BatchNormalization()(x)
            if cfg.get("pool", False):
                x = layers.MaxPooling2D(pool_size=cfg.get("pool_size", (2, 2)))(x)

        x = layers.Flatten()(x)

        for cfg in fnn_config_layers:
            x = layers.Dense(units=cfg["units"], activation=cfg.get("activation", "relu"))(x)
            if cfg.get("batchnorm", False):
                x = layers.BatchNormalization()(x)
            if cfg.get("dropout", False):
                x = layers.Dropout(rate=cfg.get("dropout_rate", 0.3))(x)

        inputs = [img_in]
        to_concat = [x]

        if aux_input_shapes:
            for name, shape in aux_input_shapes.items():
                aux_in = Input(shape=shape, name=f"{name}_input")
                inputs.append(aux_in)
                to_concat.append(aux_in)

        if aux_input_shapes:
            merged = layers.Concatenate()(to_concat)
            head_cfg = head_config_layers or [
                {"units": 32, "activation": "relu"},
                {"units": 16, "activation": "relu"},
            ]
            h = merged
            for cfg in head_cfg:
                h = layers.Dense(cfg["units"], activation=cfg.get("activation", "relu"))(h)
                if cfg.get("batchnorm", False):
                    h = layers.BatchNormalization()(h)
                if cfg.get("dropout", False):
                    h = layers.Dropout(cfg.get("dropout_rate", 0.3))(h)

            out = layers.Dense(output_units, name="raw_outputs")(h)
            out = layers.Lambda(
                lambda value: tf.stack([value[:, 0], tf.sigmoid(value[:, 1])], axis=1),
                name="final_output",
            )(out)
            model = Model(inputs=inputs, outputs=out, name="cnn_with_aux")
        else:
            out = layers.Dense(output_units, name="raw_outputs")(x)
            out = layers.Lambda(
                lambda value: tf.stack([value[:, 0], tf.sigmoid(value[:, 1])], axis=1),
                name="final_output",
            )(out)
            model = Model(inputs=img_in, outputs=out, name="cnn")

        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "model_summary.txt"), "w", encoding="utf-8") as handle:
            model.summary(print_fn=lambda line: handle.write(line + "\n"))

        return model
