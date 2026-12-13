import csv
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)


def generate_tasks(n_tasks, seed):
    rng = np.random.default_rng(seed)
    tasks = []

    for task_id in range(1, n_tasks + 1):
        # 75% quick tasks, 25% heavy tasks
        is_heavy = 1 if rng.random() < 0.25 else 0

        if is_heavy == 0:
            task_type = int(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10]))
            input_size = int(np.clip(rng.normal(220, 130), 10, 1200))
            flag_io = int(rng.random() < 0.15)
            flag_batch = int(rng.random() < 0.10)
            work_ms = int(rng.integers(20, 46))
        else:
            task_type = int(rng.choice([1, 2, 3], p=[0.10, 0.35, 0.55]))
            input_size = int(np.clip(rng.normal(2400, 950), 400, 6000))
            flag_io = int(rng.random() < 0.75)
            flag_batch = int(rng.random() < 0.70)
            work_ms = int(rng.integers(260, 421))

        inter_arrival_ms = int(rng.integers(12, 23))
        tasks.append(
            [
                task_id,
                task_type,
                input_size,
                flag_io,
                flag_batch,
                is_heavy,
                work_ms,
                inter_arrival_ms,
            ]
        )

    return tasks


def save_csv(path, rows):
    header = [
        "id",
        "task_type",
        "input_size",
        "flag_io",
        "flag_batch",
        "true_label",
        "work_ms",
        "inter_arrival_ms",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    # 1. Generate training traces (2000 tasks) and evaluation workload (120 tasks)
    train_rows = generate_tasks(2000, seed=42)
    eval_rows = generate_tasks(120, seed=99)

    save_csv("data/train_tasks.csv", train_rows)
    save_csv("data/eval_workload.csv", eval_rows)

    train_arr = np.array(train_rows, dtype=float)
    X = train_arr[:, 1:5]  # task_type, input_size, flag_io, flag_batch
    y = train_arr[:, 5].astype(int)  # true_label (0=quick, 1=heavy)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Scale features and train Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    print(f"Test Set Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Quick", "Heavy"]))

    # Check accuracy on the evaluation workload
    eval_arr = np.array(eval_rows, dtype=float)
    eval_pred = clf.predict(scaler.transform(eval_arr[:, 1:5]))
    eval_acc = accuracy_score(eval_arr[:, 5].astype(int), eval_pred)
    print(f"Evaluation Workload (120 tasks) Accuracy: {eval_acc * 100:.2f}%")

    # 3. Export model parameters for C dispatcher
    with open("data/model_params.txt", "w") as f:
        f.write(" ".join(f"{v:.8f}" for v in scaler.mean_) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in scaler.scale_) + "\n")
        f.write(" ".join(f"{v:.8f}" for v in clf.coef_[0]) + "\n")
        f.write(f"{clf.intercept_[0]:.8f}\n")

    print("\nSaved:")
    print("  - data/train_tasks.csv")
    print("  - data/eval_workload.csv")
    print("  - data/model_params.txt")


if __name__ == "__main__":
    main()
