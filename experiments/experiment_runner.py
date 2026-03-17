import requests
import time

BASE_URL = "http://127.0.0.1:8001"

USER_ID = 0
EPOCHS = 2


def post(endpoint, payload=None):
    url = f"{BASE_URL}{endpoint}"
    response = requests.post(url, json=payload)
    return response.json()


def get(endpoint):
    url = f"{BASE_URL}{endpoint}"
    response = requests.get(url)
    return response.json()


print("===== EXPERIMENT START =====")

# ------------------------------
# 1️⃣ BASELINE TRAINING
# ------------------------------
print("\n[1] Training Full Baseline Model...")
start = time.time()
post("/train", {"epochs": EPOCHS})
baseline_time = round(time.time() - start, 2)

baseline_eval = get("/evaluate-full")
baseline_acc = baseline_eval["test_accuracy"]

print(f"Baseline Accuracy: {baseline_acc}")


# ------------------------------
# 2️⃣ FULL RETRAIN (GOLD STANDARD)
# ------------------------------
print("\n[2] Full Retrain Without User...")
start = time.time()
post("/unlearn", {"user_id": USER_ID})
full_retrain_time = round(time.time() - start, 2)

full_eval = get("/evaluate-full")
full_acc = full_eval["test_accuracy"]

print(f"Full Retrain Accuracy: {full_acc}")


# ------------------------------
# 3️⃣ SISA TRAINING
# ------------------------------
print("\n[3] Training Shards...")
start = time.time()
post("/train-shards", {"epochs": EPOCHS})
sisa_train_time = round(time.time() - start, 2)

sisa_before = get("/evaluate-sisa")
sisa_before_acc = sisa_before["test_accuracy"]

print(f"SISA Before Unlearning Accuracy: {sisa_before_acc}")


# ------------------------------
# 4️⃣ SISA UNLEARNING
# ------------------------------
print("\n[4] SISA Unlearning...")
start = time.time()
post("/sisa-unlearn", {"user_id": USER_ID, "epochs": 1})
sisa_unlearn_time = round(time.time() - start, 2)

sisa_after = get("/evaluate-sisa")
sisa_after_acc = sisa_after["test_accuracy"]

print(f"SISA After Unlearning Accuracy: {sisa_after_acc}")


# ------------------------------
# FINAL RESULTS
# ------------------------------
print("\n===== FINAL RESULTS =====")
print(f"Baseline Accuracy:         {baseline_acc} | Time: {baseline_time}s")
print(f"Full Retrain Accuracy:     {full_acc} | Time: {full_retrain_time}s")
print(f"SISA Before Accuracy:      {sisa_before_acc} | Time: {sisa_train_time}s")
print(f"SISA After Accuracy:       {sisa_after_acc} | Time: {sisa_unlearn_time}s")

print("\n===== EXPERIMENT COMPLETE =====")
