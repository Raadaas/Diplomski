"""
Subprocess worker for the web interface.
Reads JSON config from stdin, runs the orchestrator, emits JSON-lines to stdout.
"""
import sys
import os
import json
import builtins
import warnings
import traceback

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def emit(evt_type: str, **kw) -> None:
    # Use sys.stdout directly — builtins.print is patched later, this avoids recursion.
    sys.stdout.write(json.dumps({"type": evt_type, **kw}) + "\n")
    sys.stdout.flush()


def _safe(v):
    """Convert numpy / float edge-cases to JSON-safe Python scalars."""
    import numpy as np
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if (v != v or v == float("inf") or v == float("-inf")) else float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, float):
        return None if (v != v or v == float("inf") or v == float("-inf")) else v
    return v


def _serialize(obj):
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(i) for i in obj]
    return _safe(obj)


def main():
    cfg = json.loads(sys.stdin.read())
    df_path = cfg["df_path"]
    features = cfg["features"]
    mode = cfg.get("mode", "rule")
    contamination = float(cfg.get("contamination", 0.05))

    import pandas as pd
    import orchestrator as orch

    orch.CONTAMINATION = contamination

    # Buffer to handle print(..., end=" ") patterns (same-line continuations)
    _buf = [""]

    _orig_print = builtins.print

    def _log_print(*args, **kwargs):
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        text = sep.join(str(a) for a in args)
        _buf[0] += text
        if end == "\n":
            emit("log", text=_buf[0])
            _buf[0] = ""
        else:
            _buf[0] += end

    builtins.print = _log_print

    try:
        df = pd.read_pickle(df_path)
        rule_result = llm_result = None

        if mode in ("rule", "both"):
            rule_result = orch.RuleBasedOrchestrator().run(df, features)

        if mode in ("llm", "both"):
            llm_result = orch.LLMOrchestrator(df, features).run()

        payload: dict = {}
        if rule_result:
            payload["rule"] = _serialize(rule_result)

            all_preds = rule_result.get("all_predictions", {})
            if all_preds and features:
                n = min(len(next(iter(all_preds.values()))), len(df))
                step = max(1, n // 1500)
                indices = list(range(0, n, step))
                feat_vals = {}
                for f in features:
                    if f in df.columns:
                        col = df[f].values
                        feat_vals[f] = [
                            float(col[i]) if col[i] == col[i] else None
                            for i in indices
                        ]
                algo_anomalies = {
                    algo: [1 if preds[i] == -1 else 0 for i in indices]
                    for algo, preds in all_preds.items()
                }
                payload["chart_data"] = {
                    "indices": indices,
                    "features": feat_vals,
                    "algorithms": algo_anomalies,
                    "best_algorithm": rule_result.get("best_algorithm", ""),
                }

        if llm_result:
            payload["llm"] = _serialize(llm_result)

        emit("result", data=payload)

    except Exception:
        emit("error", text=traceback.format_exc())

    finally:
        # Flush any remaining buffered text
        if _buf[0].strip():
            emit("log", text=_buf[0])
        builtins.print = _orig_print
        emit("done")


if __name__ == "__main__":
    main()
