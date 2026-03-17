import os
import json
import numpy as np
from tensorflow import keras

SAMPLES_PER_USER = 1000


def load_mnist():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train[..., None]
    x_test = x_test[..., None]

    return x_train, y_train, x_test, y_test


def create_variant(excluded_users=None, variant_name="full", save=True):

    x_train, y_train, x_test, y_test = load_mnist()

    indices = np.arange(len(x_train))
    user_map = indices // SAMPLES_PER_USER

    if excluded_users:
        mask = np.ones(len(x_train), dtype=bool)

        for user_id in excluded_users:
            mask &= (user_map != user_id)

        x_train = x_train[mask]
        y_train = y_train[mask]

    if save:
        os.makedirs("dataset_variants", exist_ok=True)

        np.save(f"dataset_variants/{variant_name}_x.npy", x_train)
        np.save(f"dataset_variants/{variant_name}_y.npy", y_train)

        metadata = {
            "excluded_users": excluded_users,
            "remaining_samples": int(len(x_train))
        }

        with open(f"dataset_variants/{variant_name}_meta.json", "w") as f:
            json.dump(metadata, f, indent=4)

    return x_train, y_train, x_test, y_test

def load_variant(variant_name="full"):

    if variant_name == "full":
        return load_mnist()

    x_train = np.load(f"dataset_variants/{variant_name}_x.npy")
    y_train = np.load(f"dataset_variants/{variant_name}_y.npy")

    _, _, x_test, y_test = load_mnist()

    return x_train, y_train, x_test, y_test