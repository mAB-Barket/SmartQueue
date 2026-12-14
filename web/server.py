import csv
import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT_DIR, "web")
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

VALID_MODES = {"rr", "random", "smart", "rule"}
ALLOWED_PNGS = {"performance_comparison.png", "quick_vs_heavy_wait.png"}


def load_model_params():
    path = os.path.join(DATA_DIR, "model_params.txt")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    if len(lines) < 4:
        return None
    return {
        "mean": [float(v) for v in lines[0].split()],
        "scale": [float(v) for v in lines[1].split()],
        "weights": [float(v) for v in lines[2].split()],
        "bias": float(lines[3]),
    }


def load_mode_data(mode):
    csv_path = os.path.join(DATA_DIR, f"results_{mode}.csv")
    if not os.path.exists(csv_path):
        return None

    tasks = []
    wait_all, turn_all = [], []
    wait_quick, wait_heavy = [], []
    effs = []
    correct = 0
    max_finish = 0.0

    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            work_ms = int(row["work_ms"])
            work_s = work_ms / 1000.0
            wait = float(row["wait_time"])
            turn = float(row["turnaround_time"])
            fin = float(row["finish_rel"])
            label = int(row["true_label"])
            pred = int(row["predicted_lane"])

            if pred == label:
                correct += 1
            if fin > max_finish:
                max_finish = fin

            wait_all.append(wait)
            turn_all.append(turn)
            (wait_quick if label == 0 else wait_heavy).append(wait)
            effs.append(work_s / turn if turn > 0 else 1.0)

            tasks.append({
                "id": int(row["id"]),
                "worker_id": int(row["worker_id"]),
                "true_label": label,
                "predicted_lane": pred,
                "work_ms": work_ms,
                "wait_time": wait,
                "turnaround_time": turn,
                "start_rel": max(0.0, fin - work_s),
                "finish_rel": fin,
            })

    n = len(tasks)
    if n == 0 or max_finish == 0:
        return None

    eff_sum = sum(effs)
    eff_sq = sum(e * e for e in effs)
    fairness = (eff_sum * eff_sum) / (n * eff_sq) if eff_sq > 0 else 0.0

    return {
        "metrics": {
            "completed": n,
            "elapsed": round(max_finish, 4),
            "throughput": round(n / max_finish, 2),
            "avg_wait": round(sum(wait_all) / n, 4),
            "quick_wait": round(sum(wait_quick) / len(wait_quick), 4) if wait_quick else 0.0,
            "heavy_wait": round(sum(wait_heavy) / len(wait_heavy), 4) if wait_heavy else 0.0,
            "avg_turnaround": round(sum(turn_all) / n, 4),
            "fairness": round(fairness, 4),
            "accuracy": round((100.0 * correct) / n, 2) if mode != "rr" else None,
        },
        "tasks": tasks,
    }


def collect_state():
    modes_data = {}
    for m in ("rr", "random", "smart", "rule"):
        data = load_mode_data(m)
        if data:
            modes_data[m] = data
    return {
        "binary_ready": os.path.exists(os.path.join(ROOT_DIR, "smartqueue")),
        "model": load_model_params(),
        "modes": modes_data,
        "charts": [
            name for name in sorted(ALLOWED_PNGS)
            if os.path.exists(os.path.join(RESULTS_DIR, name))
        ],
    }


def ensure_ready():
    logs = []
    if not os.path.exists(os.path.join(ROOT_DIR, "smartqueue")):
        r = subprocess.run(["make", "smartqueue"], cwd=ROOT_DIR, capture_output=True, text=True, check=True)
        logs.append(r.stdout + r.stderr)
    if not os.path.exists(os.path.join(DATA_DIR, "model_params.txt")):
        r = subprocess.run(["python3", "python/generate_and_train.py"], cwd=ROOT_DIR, capture_output=True, text=True, check=True)
        logs.append(r.stdout + r.stderr)
    return "\n".join(logs)


class SmartQueueHandler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            index_path = os.path.join(WEB_DIR, "index.html")
            with open(index_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/status":
            self.send_json(collect_state())
            return

        if path.startswith("/results/"):
            fname = os.path.basename(path)
            fpath = os.path.join(RESULTS_DIR, fname)
            if fname in ALLOWED_PNGS and os.path.exists(fpath):
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            body = {}

        try:
            if parsed.path == "/api/train":
                r = subprocess.run(
                    ["python3", "python/generate_and_train.py"],
                    cwd=ROOT_DIR, capture_output=True, text=True, check=True
                )
                self.send_json({"ok": True, "output": r.stdout, "state": collect_state()})
                return

            if parsed.path == "/api/run":
                mode = body.get("mode", "all")
                pre_log = ensure_ready()

                if mode == "all":
                    r = subprocess.run(
                        ["python3", "python/evaluate_and_plot.py"],
                        cwd=ROOT_DIR, capture_output=True, text=True, check=True
                    )
                    output = (pre_log + "\n" + r.stdout).strip()
                elif mode in VALID_MODES:
                    out_csv = f"data/results_{mode}.csv"
                    r = subprocess.run(
                        ["./smartqueue", mode, "data/eval_workload.csv", "data/model_params.txt", out_csv],
                        cwd=ROOT_DIR, capture_output=True, text=True, check=True
                    )
                    output = (pre_log + "\n" + r.stdout).strip()
                else:
                    self.send_json({"ok": False, "error": f"Invalid mode: {mode}"}, status=400)
                    return

                self.send_json({"ok": True, "output": output, "state": collect_state()})
                return

            self.send_error(404, "Unknown endpoint")
        except subprocess.CalledProcessError as exc:
            self.send_json({
                "ok": False,
                "error": exc.stderr or exc.stdout or str(exc)
            }, status=500)


if __name__ == "__main__":
    port = 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), SmartQueueHandler)
    print(f"SmartQueue Dashboard running at http://localhost:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
