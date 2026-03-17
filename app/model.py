import os
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import logging
import json
import time
from datetime import datetime
from data.dataset_variants import create_variant, load_variant

SEED = 42

os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

NUM_SHARDS = 5
SAMPLES_PER_USER = 1000



LOG_DIR = "logs"
LOG_FILE = "logs/predictions.log"

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


MODEL_DIR = "saved_models"
MODEL_PATH = os.path.join(MODEL_DIR, "mnist_model.keras")



def build_cnn_model():
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def load_or_create_model():

    if os.path.exists(MODEL_PATH):
        try:
            print("Loading existing model...")
            return keras.models.load_model(MODEL_PATH)
        except Exception as e:
            print("Model corrupted. Creating new model.")
            print("Error:", e)

    print("Creating new model...")
    return build_cnn_model()


def train_model(epochs=3, variant_name="full"):

    x_train, y_train, x_test, y_test = load_variant(variant_name)

    model = keras.models.Sequential([
    keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

    model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=64,
        verbose=1
    )

    model.save(MODEL_PATH)

    return {
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1])
    }



def predict_digit(image_array, user_id="anonymous"):

    model = load_or_create_model()

    image_array = image_array.astype("float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    image_array = np.expand_dims(image_array, axis=-1)

    predictions = model.predict(image_array)

    predicted_class = int(np.argmax(predictions, axis=1)[0])
    confidence = float(np.max(predictions))

    #  LOGGING HERE
    logging.info(
        f"user_id={user_id}, predicted_digit={predicted_class}, confidence={confidence}"
    )

    return {
        "predicted_digit": predicted_class,
        "confidence": confidence
    }
def get_shards_containing_user(user_id):

    total_samples = 60000  # MNIST training size
    indices = np.arange(total_samples)

    # Simulated user ownership
    user_map = indices // SAMPLES_PER_USER

    # Simulated shard assignment
    shard_map = user_map % NUM_SHARDS

    # Get indices belonging to that user
    user_indices = indices[user_map == user_id]

    # Find unique shards
    shards = set(shard_map[user_indices])

    return [int(s) for s in shards]


def train_shard(shard_id, epochs=3, excluded_user_id=None):

    os.makedirs("shards", exist_ok=True)

    (x_train, y_train), _ = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_train = x_train[..., None]

    indices = np.arange(len(x_train))

    # Simulated user ownership
    user_map = indices // SAMPLES_PER_USER

    # Shard assignment
    shard_map = user_map % NUM_SHARDS

    # Select only this shard
    shard_indices = indices[shard_map == shard_id]

    # If unlearning user → remove that user's samples
    if excluded_user_id is not None:
        mask = user_map[shard_indices] != excluded_user_id
        shard_indices = shard_indices[mask]

    x_shard = x_train[shard_indices]
    y_shard = y_train[shard_indices]

    model = build_cnn_model()

    model.fit(
        x_shard,
        y_shard,
        epochs=epochs,
        batch_size=128,
        verbose=1
    )

    model.save(f"shards/shard_{shard_id}.keras")

    return {
        "shard_id": shard_id,
        "num_samples": int(len(shard_indices))
    }

def train_all_shards(epochs=3):

    results = []

    for shard_id in range(NUM_SHARDS):

        logging.info(f"Training shard {shard_id}")

        shard_result = train_shard(
            shard_id=shard_id,
            epochs=epochs,
            excluded_user_id=None
        )

        results.append(shard_result)

    return {
        "num_shards": NUM_SHARDS,
        "details": results
    }


def sisa_unlearn(user_id, epochs=2):

    start_time = time.time()

    affected_shards = get_shards_containing_user(user_id)

    results = []

    for shard_id in affected_shards:
        shard_result = train_shard(
            shard_id=shard_id,
            epochs=epochs,
            excluded_user_id=user_id
        )
        results.append(shard_result)

    end_time = time.time()
    retraining_time = round(end_time - start_time, 2)

    # Calculate removed samples
    removed_samples = SAMPLES_PER_USER

    # Create log entry
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "user_id": int(user_id),
        "removed_samples": int(removed_samples),
        "affected_shards": [int(s) for s in affected_shards],
        "retraining_time_seconds": retraining_time
    }

    os.makedirs("logs", exist_ok=True)

    log_file = "logs/unlearning_log.json"

    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(log_entry)

    with open(log_file, "w") as f:
        json.dump(data, f, indent=4)

    return {
        "forgotten_user": int(user_id),
        "retrained_shards": [int(s) for s in affected_shards],
        "retraining_time_seconds": retraining_time
    }


def evaluate_full_model():

    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_test = x_test.astype("float32") / 255.0
    x_test = x_test[..., None]

    model = keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    return {
        "test_accuracy": float(accuracy)
    }

def evaluate_sisa_model():

    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_test = x_test.astype("float32") / 255.0
    x_test = x_test[..., None]

    all_predictions = []

    for shard_id in range(NUM_SHARDS):

        model = keras.models.load_model(f"shards/shard_{shard_id}.keras")
        preds = model.predict(x_test, verbose=0)
        all_predictions.append(preds)

    # Average predictions
    avg_predictions = np.mean(all_predictions, axis=0)

    predicted_labels = np.argmax(avg_predictions, axis=1)

    accuracy = np.mean(predicted_labels == y_test)

    return {
        "test_accuracy": float(accuracy)
    }



