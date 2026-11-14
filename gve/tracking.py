"""Log a run to MLflow (local ./mlruns) if MLflow is installed: params, flattened metrics and the report."""
from __future__ import annotations

from typing import Dict

from . import config as C


def flatten(res: Dict) -> Dict[str, float]:
    out = {}
    for model, m in res.get("models", {}).items():
        key = model.replace(" ", "_").replace("(", "").replace(")", "").lower()
        for task, r in m.get("metrics", {}).items():
            for k in ("accuracy", "macro_f1", "ece", "mean_consistency"):
                if k in r:
                    out[f"{key}.{task}.{k}"] = float(r[k])
    if "onnx" in res and "top1_agreement" in res["onnx"]:
        out["onnx.top1_agreement"] = float(res["onnx"]["top1_agreement"])
    return out


def log_run(res: Dict) -> None:
    import mlflow
    mlflow.set_tracking_uri((C.ROOT / "mlruns").as_uri())
    mlflow.set_experiment("garment-vision-eval")
    with mlflow.start_run(run_name=res["run_at"]):
        mlflow.log_params({"device": res["device"], "test_images": res["data"].get("split_sizes", {}).get("test"),
                           "deployed_model": res.get("deployed_model")})
        mlflow.log_metrics(flatten(res))
        report = C.RESULTS / "report.md"
        if report.exists():
            mlflow.log_artifact(str(report))
