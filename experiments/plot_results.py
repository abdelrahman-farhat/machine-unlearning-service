import matplotlib.pyplot as plt

# =========================
# Experiment Results
# =========================

methods = ["Baseline", "Full Retrain", "SISA Before", "SISA After"]
accuracy = [0.9797, 0.9871, 0.9785, 0.9785]

runtime_methods = ["Full Retrain", "Selective Retrain"]
runtime = [10.57, 0.01]

forgetting_state = ["Before Unlearning", "After Unlearning"]
forgetting_accuracy = [0.85, 0.40]   # example values


# =========================
# Accuracy vs Method
# =========================

plt.figure()
plt.bar(methods, accuracy)

plt.title("Accuracy vs Method")
plt.xlabel("Method")
plt.ylabel("Accuracy")
plt.ylim(0.95, 1.0)

plt.savefig("accuracy_vs_method.png", dpi=300)


# =========================
# Runtime Comparison
# =========================

plt.figure()
plt.bar(runtime_methods, runtime)

plt.title("Runtime Comparison")
plt.xlabel("Method")
plt.ylabel("Runtime (seconds)")

plt.savefig("runtime_comparison.png", dpi=300)


# =========================
# Forgetting Effectiveness
# =========================

plt.figure()
plt.bar(forgetting_state, forgetting_accuracy)

plt.title("Forgetting Effectiveness")
plt.xlabel("State")
plt.ylabel("Accuracy on Removed Data")

plt.savefig("forgetting_effectiveness.png", dpi=300)


print("Plots generated successfully.")