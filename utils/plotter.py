# utils/plotter.py
import matplotlib.pyplot as plt
import os
import json

def plot_training_curves(history, out_dir="results/plots"):
    """
    history: dict with keys:
      train_loss, eval_loss, train_accuracy, eval_accuracy (lists)
    """
    os.makedirs(out_dir, exist_ok=True)

    # Loss
    plt.figure(figsize=(8,5))
    if "train_loss" in history: plt.plot(history["train_loss"], label="train_loss")
    if "eval_loss" in history: plt.plot(history["eval_loss"], label="eval_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curve")
    loss_path = os.path.join(out_dir, "loss_curve.png")
    plt.savefig(loss_path)
    plt.close()

    # Accuracy
    plt.figure(figsize=(8,5))
    if "train_accuracy" in history: plt.plot(history["train_accuracy"], label="train_acc")
    if "eval_accuracy" in history: plt.plot(history["eval_accuracy"], label="eval_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")
    acc_path = os.path.join(out_dir, "accuracy_curve.png")
    plt.savefig(acc_path)
    plt.close()

    # Save history json
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return {"loss_path": loss_path, "acc_path": acc_path}
