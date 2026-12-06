"""ЛР3 — навчання нейронної мережі на MNIST та експерименти.

Студент: Кулинич Дмитро Андрійович, група КН-2528Б.

Запуск:
    python train.py            # повний набір експериментів
    python train.py --epochs 2 # швидка перевірка
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from download_mnist import download
from mlp import MLP
from mnist_loader import load_mnist

RESULTS_DIR = "results"

EXPERIMENTS = [
    {
        "id": "E1",
        "name": "Мала вибірка: 5 000 / 2 000, 128 нейронів, 5 епох",
        "train": 5000, "test": 2000, "hidden": [128], "epochs": 5,
    },
    {
        "id": "E2",
        "name": "Повна вибірка: 60 000 / 5 000, 128 нейронів, 5 епох",
        "train": 60000, "test": 5000, "hidden": [128], "epochs": 5,
    },
    {
        "id": "E3",
        "name": "64 нейрони замість 128, 5 епох",
        "train": 60000, "test": 5000, "hidden": [64], "epochs": 5,
    },
    {
        "id": "E4",
        "name": "10 епох замість 5, 128 нейронів",
        "train": 60000, "test": 5000, "hidden": [128], "epochs": 10,
    },
    {
        "id": "E5",
        "name": "Два приховані шари 128 + 64, 10 епох",
        "train": 60000, "test": 5000, "hidden": [128, 64], "epochs": 10,
    },
]


def run_experiment(x_train, y_train, x_test, y_test, exp: dict, lr: float,
                   batch_size: int, momentum: float) -> dict:
    model = MLP([784, *exp["hidden"], 10])
    started = time.time()
    history = {"loss": [], "test_accuracy": []}
    for epoch in range(1, exp["epochs"] + 1):
        loss = model.train_epoch(x_train, y_train, batch_size, lr, momentum)
        accuracy = model.evaluate(x_test, y_test)
        history["loss"].append(round(loss, 4))
        history["test_accuracy"].append(round(accuracy, 4))
        print(f"  епоха {epoch:2d}/{exp['epochs']}: loss={loss:.4f}, "
              f"test accuracy={accuracy:.2%}")
    elapsed = time.time() - started
    return {
        **{k: exp[k] for k in ("id", "name", "train", "test", "hidden", "epochs")},
        "accuracy": round(history["test_accuracy"][-1], 4),
        "history": history,
        "seconds": round(elapsed, 1),
        "model": model,
    }


def save_plots(results: list[dict], x_test, y_test) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Порівняння точності
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [r["id"] for r in results]
    values = [r["accuracy"] * 100 for r in results]
    bars = ax.bar(labels, values, color="#2563eb")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5,
                f"{value:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Точність на тестовій вибірці, %")
    ax.set_title("Порівняння експериментів (ЛР3, MNIST)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Криві навчання для експерименту з повною вибіркою
    best = next((r for r in results if r["id"] == "E2"), results[0])
    epochs = list(range(1, len(best["history"]["loss"]) + 1))
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(epochs, best["history"]["loss"], "o-", color="#dc2626", label="loss")
    ax1.set_xlabel("Епоха")
    ax1.set_ylabel("Cross-entropy loss", color="#dc2626")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [a * 100 for a in best["history"]["test_accuracy"]],
             "s-", color="#16a34a", label="accuracy")
    ax2.set_ylabel("Точність, %", color="#16a34a")
    ax1.set_title(f"Навчання: {best['name']}")
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/training_curves.png", dpi=150)
    plt.close(fig)

    # 3. Приклад, на якому мережа помилилась
    final = results[-1]["model"]
    pred = final.predict(x_test)
    wrong = np.where(pred != y_test)[0]
    if len(wrong):
        idx = int(wrong[0])
        image = x_test[idx].reshape(28, 28)
        fig, ax = plt.subplots(figsize=(3.2, 3.4))
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Істинна: {y_test[idx]}, прогноз: {pred[idx]}")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(f"{RESULTS_DIR}/misclassified.png", dpi=150)
        plt.close(fig)
        np.save(f"{RESULTS_DIR}/misclassified_index.npy", np.array([idx]))
    return int(len(np.where(final.predict(x_test) != y_test)[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST MLP — ЛР3")
    parser.add_argument("--epochs", type=int, help="перевизначити кількість епох")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--momentum", type=float, default=0.9)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    download("data")
    x_train, y_train, x_test, y_test = load_mnist("data")
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    results = []
    for exp in EXPERIMENTS:
        exp = dict(exp)
        if args.epochs:
            exp["epochs"] = args.epochs
        print(f"\n[{exp['id']}] {exp['name']}")
        xt = x_train[:exp["train"]]
        yt = y_train[:exp["train"]]
        xv = x_test[:exp["test"]]
        yv = y_test[:exp["test"]]
        results.append(run_experiment(xt, yt, xv, yv, exp, args.lr,
                                      args.batch_size, args.momentum))

    wrong_total = save_plots(results, x_test[:5000], y_test[:5000])

    serializable = [{k: v for k, v in r.items() if k != "model"} for r in results]
    with open(f"{RESULTS_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

    lines = ["ЛР3 — результати експериментів (MNIST)", ""]
    for r in results:
        hidden = "+".join(map(str, r["hidden"]))
        lines.append(f"{r['id']}: train={r['train']}, test={r['test']}, "
                     f"hidden={hidden}, epochs={r['epochs']} -> "
                     f"accuracy={r['accuracy']:.2%} ({r['seconds']} c)")
    base = results[0]["accuracy"]
    lines += [
        "",
        f"Приріст E2 відносно E1: {(results[1]['accuracy'] - base) * 100:+.2f} в.п.",
        f"Різниця E3 відносно E2: {(results[2]['accuracy'] - results[1]['accuracy']) * 100:+.2f} в.п.",
        f"Різниця E4 відносно E2: {(results[3]['accuracy'] - results[1]['accuracy']) * 100:+.2f} в.п.",
        f"Різниця E5 відносно E4: {(results[4]['accuracy'] - results[3]['accuracy']) * 100:+.2f} в.п.",
        f"Помилкових тестових прикладів у фінальній моделі: {wrong_total} з 5000",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    with open(f"{RESULTS_DIR}/summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
