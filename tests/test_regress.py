import copy

from gve.regress import compare, main

BASE = {"deployed_model": "cnn", "data": {"leakage_cross_split_groups": 0}, "onnx": {"top1_agreement": 1.0},
        "models": {"cnn": {"metrics": {"usage": {"accuracy": 0.80, "macro_f1": 0.70, "ece": 0.05,
                                                 "mean_consistency": 0.95}}},
                   "zs": {"metrics": {"usage": {"accuracy": 0.5, "macro_f1": 0.4, "ece": 0.4}}}}}


def test_same_model_passes():
    assert compare(BASE, BASE) == []


def test_drop_beyond_tolerance_fails_within_passes():
    c = copy.deepcopy(BASE)
    c["models"]["cnn"]["metrics"]["usage"]["macro_f1"] = 0.695
    assert compare(c, BASE, tolerance=0.01) == []
    c["models"]["cnn"]["metrics"]["usage"]["macro_f1"] = 0.65
    assert any("macro_f1" in f for f in compare(c, BASE, tolerance=0.01))


def test_consistency_onnx_and_leakage_floors():
    c = copy.deepcopy(BASE)
    c["models"]["cnn"]["metrics"]["usage"]["mean_consistency"] = 0.90
    c["onnx"]["top1_agreement"] = 0.97
    c["data"]["leakage_cross_split_groups"] = 2
    fails = compare(c, BASE)
    assert any("consistency" in f for f in fails) and any("ONNX" in f for f in fails) \
        and any("leakage" in f for f in fails)


def test_ece_floor_only_for_deployed_model():
    assert compare(BASE, BASE) == []                    # zero-shot ECE 0.4 is reported, not gated
    c = copy.deepcopy(BASE)
    c["models"]["cnn"]["metrics"]["usage"]["ece"] = 0.3
    assert any("ECE" in f for f in compare(c, BASE))


def test_cli_exit_codes(tmp_path):
    import json
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps(BASE))
    worse = copy.deepcopy(BASE)
    worse["models"]["cnn"]["metrics"]["usage"]["accuracy"] = 0.6
    c.write_text(json.dumps(worse))
    assert main(["--candidate", str(b), "--baseline", str(b)]) == 0
    assert main(["--candidate", str(c), "--baseline", str(b)]) == 1


def test_small_test_split_fails_gate():
    c = copy.deepcopy(BASE)
    c["data"]["split_sizes"] = {"train": 18000, "val": 2900, "test": 427}
    assert any("test split" in f for f in compare(c, BASE))
    c["data"]["split_sizes"] = {"train": 14000, "val": 3000, "test": 3000}
    assert compare(c, BASE) == []
