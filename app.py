import subprocess
import sys
import os
import json
import uuid
import tempfile
import socket
import threading
import queue as _queue_mod

import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

_temp_files: dict = {}

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_worker.py")

# ── Live NodeMCU state ────────────────────────────────────────────────────────
_live_lock = threading.Lock()
_live_buffer: list = []
_live_features: list = []
_live_contamination: float = 0.05
_live_algorithm: str | None = None
_live_algo_at: int = 0       # buffer length when algo was last chosen
_live_queues: list = []      # one Queue per SSE client

MIN_LIVE_POINTS = 30
ALGO_RESELECT_EVERY = 50


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def _broadcast_live(event_dict: dict) -> None:
    """Send event to all live SSE listeners. Must be called under _live_lock."""
    msg = json.dumps(event_dict)
    dead = []
    for q in _live_queues:
        try:
            q.put_nowait(msg)
        except Exception:
            dead.append(q)
    for q in dead:
        try:
            _live_queues.remove(q)
        except ValueError:
            pass


def _run_live_detection(buf: list, features: list, contamination: float,
                        latest: dict, algo_name: str | None) -> dict:
    """
    algo_name=None  → run full orchestrator to pick best algorithm
    algo_name=<str> → use that algorithm directly (fast path)
    """
    import pandas as pd
    import orchestrator as orch

    orch.CONTAMINATION = contamination
    base = {"values": {f: latest.get(f) for f in features}, "n_buffered": len(buf)}

    try:
        df = pd.DataFrame(buf)
        valid_feats = [f for f in features if f in df.columns]
        if not valid_feats:
            return {**base, "is_anomaly": None,
                    "message": "Kolone nisu pronađene u podacima"}

        df = df[valid_feats].dropna()
        if len(df) < MIN_LIVE_POINTS:
            return {**base, "is_anomaly": None, "message": "Nedovoljno validnih redova"}

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[valid_feats].values)

        if algo_name is None:
            orq = orch.RuleBasedOrchestrator()
            r = orq.run(df, valid_feats)
            algo_name = r["best_algorithm"]

        runner = orch.AlgorithmRunner()
        preds = runner.run(algo_name, X_scaled, contamination)
        is_anomaly = bool(preds[-1] == -1)

        return {
            **base,
            "is_anomaly": is_anomaly,
            "algorithm": algo_name,
            "anomaly_count": int((preds == -1).sum()),
            "anomaly_pct": float((preds == -1).mean() * 100),
        }
    except Exception as e:
        return {**base, "is_anomaly": None, "message": f"Greška: {str(e)[:120]}"}


# ── Existing routes ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", server_ip=_get_local_ip())


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "Nema fajla"}), 400

    f = request.files["file"]
    fname = f.filename.lower()

    try:
        if fname.endswith(".csv"):
            df = pd.read_csv(f)
        elif fname.endswith((".xlsx", ".xls")):
            df = pd.read_excel(f)
        else:
            return jsonify({"error": "Podržani formati: CSV, XLSX, XLS"}), 400
    except Exception as e:
        return jsonify({"error": f"Greška pri čitanju fajla: {e}"}), 400

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return jsonify({"error": "Dataset nema numeričkih kolona"}), 400

    file_id = str(uuid.uuid4())
    tmp = os.path.join(tempfile.gettempdir(), f"anomaly_{file_id}.pkl")
    df.to_pickle(tmp)
    _temp_files[file_id] = tmp

    return jsonify({
        "file_id": file_id,
        "filename": f.filename,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": df.columns.tolist(),
        "numeric_columns": numeric_cols,
        "preview": df.head(8).fillna("").to_dict(orient="records"),
    })


@app.route("/stream")
def stream():
    file_id = request.args.get("file_id", "")
    features = request.args.getlist("features")
    mode = request.args.get("mode", "rule")
    contamination = request.args.get("contamination", "0.05")

    if file_id not in _temp_files:
        def _err():
            yield f"data: {json.dumps({'type':'error','text':'Fajl nije pronađen. Ponovo uploadujte.'})}\n\n"
            yield f"data: {json.dumps({'type':'done'})}\n\n"
        return Response(_err(), mimetype="text/event-stream")

    config = {
        "df_path": _temp_files[file_id],
        "features": features,
        "mode": mode,
        "contamination": float(contamination),
    }

    def generate():
        proc = subprocess.Popen(
            [sys.executable, WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        proc.stdin.write(json.dumps(config))
        proc.stdin.close()

        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            try:
                json.loads(line)
                yield f"data: {line}\n\n"
            except json.JSONDecodeError:
                yield f"data: {json.dumps({'type':'log','text':line})}\n\n"

        proc.wait()

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Live NodeMCU routes ───────────────────────────────────────────────────────

@app.route("/push", methods=["POST"])
def push():
    global _live_buffer, _live_algorithm, _live_algo_at

    reading = request.get_json(force=True, silent=True)
    if not reading or not isinstance(reading, dict):
        return jsonify({"error": "Očekujem JSON objekt"}), 400

    with _live_lock:
        _live_buffer.append(reading)
        if len(_live_buffer) > 200:
            _live_buffer = _live_buffer[-200:]
        buf_snapshot = list(_live_buffer)
        features = list(_live_features)
        contamination = _live_contamination
        n = len(buf_snapshot)
        need_reselect = (_live_algorithm is None) or \
                        ((n - _live_algo_at) >= ALGO_RESELECT_EVERY)
        current_algo = None if need_reselect else _live_algorithm

    if n < MIN_LIVE_POINTS:
        event = {
            "type": "reading",
            "values": {f: reading.get(f) for f in features} if features else reading,
            "n_buffered": n,
            "min_points": MIN_LIVE_POINTS,
            "is_anomaly": None,
            "message": f"Sakupljam podatke... {n}/{MIN_LIVE_POINTS}",
        }
        with _live_lock:
            _broadcast_live(event)
        return jsonify({"ok": True, "n_buffered": n})

    result = _run_live_detection(buf_snapshot, features, contamination,
                                 reading, current_algo)

    if result.get("algorithm"):
        with _live_lock:
            _live_algorithm = result["algorithm"]
            if need_reselect:
                _live_algo_at = n

    with _live_lock:
        _broadcast_live({"type": "reading", **result})

    return jsonify({"ok": True, "n_buffered": n})


@app.route("/live-stream")
def live_stream():
    global _live_buffer, _live_features, _live_contamination
    global _live_algorithm, _live_algo_at

    features = request.args.getlist("features")
    contamination = float(request.args.get("contamination", "0.05"))

    with _live_lock:
        _live_features = features
        _live_contamination = contamination
        _live_buffer = []
        _live_algorithm = None
        _live_algo_at = 0

    q = _queue_mod.Queue(maxsize=200)
    with _live_lock:
        _live_queues.append(q)

    def generate():
        try:
            yield f"data: {json.dumps({'type': 'connected', 'text': 'Čekam podatke s NodeMCU...'})}\n\n"
            while True:
                try:
                    msg = q.get(timeout=30)
                    yield f"data: {msg}\n\n"
                except _queue_mod.Empty:
                    yield f"data: {json.dumps({'type': 'ping'})}\n\n"
        finally:
            with _live_lock:
                try:
                    _live_queues.remove(q)
                except ValueError:
                    pass

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/live-export")
def live_export():
    with _live_lock:
        buf = list(_live_buffer)
    if not buf:
        return jsonify({"error": "Nema podataka za izvoz"}), 400
    import io
    df = pd.DataFrame(buf)
    csv_str = df.to_csv(index=False)
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=live_data.csv"},
    )


if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True, threaded=True, port=5000)
