from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from app.model import train_model, predict_digit, get_shards_containing_user
from tensorflow import keras
from app.model import train_all_shards
from app.model import sisa_unlearn
from app.model import evaluate_full_model, evaluate_sisa_model
from app.model import train_model
from typing import Optional
from app.unlearning import unlearn_user
from pydantic import BaseModel

class UnlearnRequest(BaseModel):
    user_id: int

app = FastAPI(title="MNIST ML Service")

class TrainRequest(BaseModel):
    epochs: int
    variant_name: Optional[str] = "full"


@app.post("/train")
def train_endpoint(request: TrainRequest):
    results = train_model(
    epochs=request.epochs,
    variant_name=request.variant_name
    )
    return {
        "status": "training_completed",
        "results": results
    }

@app.get("/predict-sample")
def predict_sample(user_id: str = "test_user"):

    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

    sample_image = x_test[0]
    true_label = int(y_test[0])

    prediction = predict_digit(sample_image, user_id=user_id)

    return {
        "user_id": user_id,
        "true_label": true_label,
        "prediction": prediction
    }

@app.get("/shard-lookup")
def shard_lookup(user_id: int):

    shards = get_shards_containing_user(user_id)

    return {
        "user_id": user_id,
        "affected_shards": shards
    }
@app.post("/train-shards")
def train_shards_endpoint(epochs: int = 3):

    result = train_all_shards(epochs=epochs)

    return {
        "status": "all_shards_trained",
        "result": result
    }

@app.post("/sisa-unlearn")
def sisa_unlearn_endpoint(user_id: int, epochs: int = 2):

    result = sisa_unlearn(user_id=user_id, epochs=epochs)

    return {
        "status": "sisa_unlearning_completed",
        "result": result
    }

class UnlearnRequest(BaseModel):
    user_id: int
    epochs: int = 2


@app.post("/unlearn")
def unlearn_endpoint(request: UnlearnRequest):

    result = sisa_unlearn(
        user_id=request.user_id,
        epochs=request.epochs
    )

    return {
        "status": "unlearning_completed",
        "result": result
    }

@app.get("/evaluate-full")
def evaluate_full():
    return evaluate_full_model()


@app.get("/evaluate-sisa")
def evaluate_sisa():
    return evaluate_sisa_model()

class FullUnlearnRequest(BaseModel):
    user_id: int
    epochs: int = 2

@app.post("/unlearn-full")
def unlearn_full(request: FullUnlearnRequest):

    result = train_model(
        epochs=request.epochs,
        excluded_user_id=request.user_id
    )

    return {
        "status": "full_unlearning_completed",
        "result": result
    }

@app.post("/unlearn")
def unlearn_endpoint(request: UnlearnRequest):

    result = unlearn_user(request.user_id)

    return {
        "status": "unlearning_completed",
        "result": result
    }
