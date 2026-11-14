"""End-to-end on synthetic data: curation -> zero-shot + probe (fake encoder) -> CNN -> ONNX -> report -> gate -> API."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from gve import run as R
from synth import FakeEncoder, draw, jpeg, make_raw


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    import gve.config as C
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("proj")
    for name in ("DATA_DIR", "RESULTS", "MODELS"):
        mp.setattr(C, name, root / name.lower())
    mp.setattr(C, "ROOT", root)
    mp.setattr(C, "MIN_CLASS_COUNT", {"articleType": 20, "baseColour": 20, "usage": 20})
    mp.setattr(C, "IMG_SIZE", 64)
    mp.setattr("gve.models.device", lambda: "cpu")   # CPU: same numerics as CI and the ONNX check
    mp.setattr(R, "make_encoder", lambda mid: FakeEncoder(mid.split("/")[-1]))
    (root / "README.md").write_text("# x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n")
    from gve.data import build
    build(raw=make_raw(480))
    res = R.run(epochs=3, n_boot=50, pretrained=False, log=lambda *a: None)
    code = R.write_outputs(res, log=lambda *a: None)
    yield res, code, root
    mp.undo()


def test_all_models_scored_with_cis(result):
    res, _, _ = result
    names = set(res["models"])
    assert {"clip-vit-base-patch32 zero-shot", "clip-vit-base-patch32 linear probe",
            "siglip-base-patch16-224 linear probe", "ResNet-18 fine-tuned"} <= names
    for m in res["models"].values():
        for task, r in m["metrics"].items():
            lo, hi = r["macro_f1_ci95"]
            assert lo <= r["macro_f1"] <= hi + 1e-9
            assert set(r["robustness"]) >= {"blur", "hflip", "crop_85"}
    assert res["errors"] == {}


def test_models_learn_the_synthetic_task(result):
    res, _, _ = result
    probe = res["models"]["clip-vit-base-patch32 linear probe"]["metrics"]
    assert probe["baseColour"]["accuracy"] > 0.6          # colour histogram features make colour learnable
    assert probe["articleType"]["accuracy"] > 0.5


def test_onnx_parity_report_readme_and_gate(result):
    res, code, root = result
    assert res["onnx"]["top1_agreement"] >= 0.99
    from gve.regress import compare, load_floors
    assert code == 0, compare(res, res, floors=load_floors())   # first run becomes the baseline and passes
    assert (root / "results" / "baseline.json").exists()
    readme = (root / "README.md").read_text()
    assert "Robustness of the deployed model" in readme and "old" not in readme
    assert json.loads((root / "results" / "metrics.json").read_text())["deployed_model"] == "ResNet-18 fine-tuned"


def test_api_predicts_from_onnx(result, monkeypatch):
    from fastapi.testclient import TestClient
    import gve.api as api
    _, _, root = result
    monkeypatch.setattr(api, "MODEL", root / "models" / "garment_resnet18.onnx")
    monkeypatch.setattr(api, "_pred", None)
    c = TestClient(api.app)
    assert c.get("/health").json()["model_loaded"]
    r = c.post("/predict", files={"file": ("x.jpg", jpeg(draw("Dresses", "Red", "Formal")), "image/jpeg")})
    assert r.status_code == 200
    attrs = r.json()["attributes"]
    assert set(attrs) == {"articleType", "baseColour", "usage"}
    assert abs(sum(a["probability"] for a in attrs["usage"]) - 1) < 1e-3
    assert c.post("/predict", files={"file": ("x.jpg", b"nope", "image/jpeg")}).status_code == 422


def test_report_only_adds_diffusion_result(result):
    import gve.config as C
    _, _, root = result
    (root / "results" / "diffusion.json").write_text(json.dumps({"summary": "Adding 192 SD-Turbo images ..."}))
    with pytest.MonkeyPatch.context() as mp:
        for name in ("DATA_DIR", "RESULTS", "MODELS"):
            mp.setattr(C, name, root / name.lower())
        mp.setattr(C, "ROOT", root)
        with pytest.raises(SystemExit) as e:
            R.main(["--report-only"])
    assert e.value.code == 0
    assert "Adding 192 SD-Turbo images" in (root / "README.md").read_text()


def test_calibration_recorded(result):
    res, _, _ = result
    cal = res["models"]["ResNet-18 fine-tuned"]["calibration"]
    assert set(cal["temperature"]) == {"articleType", "baseColour", "usage"}
    assert all(0.25 <= t <= 4.0 for t in cal["temperature"].values())
