from ktide.train.adaptive import DEFAULTS, lr_factor, next_phase, survivors
from ktide.train.task_metric import chrf, key_point_coverage, paired_bootstrap, summarize


def test_lr_factor_warmup_constant_cooldown():
    s = {"warmup": 10}
    assert lr_factor(0, s) == 0.1 and lr_factor(9, s) == 1.0 and lr_factor(500, s) == 1.0
    s |= {"decay_start": 100, "decay_steps": 50}
    assert lr_factor(100, s) == 1.0 and lr_factor(125, s) == 0.5 and lr_factor(150, s) == 0.0
    assert lr_factor(999, s) == 0.0


def state():
    return {"phase": "stable", "best": 0.20, "best_epoch": 2, "bad": 0}


def test_patience_starts_cooldown_then_finishes():
    plan = DEFAULTS | {"min_epochs": 3, "max_epochs": 10, "patience": 2, "cooldown_epochs": 1}
    st = state()
    assert next_phase(st, 3, 0.22, plan) == "improved" and st["best_epoch"] == 3
    assert next_phase(st, 4, 0.21, plan) == "none"
    assert next_phase(st, 5, 0.215, plan) == "start_cooldown"
    assert st["phase"] == "cooldown" and st["cooldown_end"] == 6
    assert next_phase(st, 6, 0.30, plan) == "finish"


def test_max_epochs_forces_cooldown_even_when_improving():
    plan = DEFAULTS | {"min_epochs": 3, "max_epochs": 5, "patience": 2, "cooldown_epochs": 1}
    st = state()
    assert next_phase(st, 3, 0.3, plan) == "improved"
    assert next_phase(st, 4, 0.4, plan) == "improved+start_cooldown"
    assert next_phase(st, 5, 0.1, plan) == "finish"


def test_no_stop_before_min_epochs():
    plan = DEFAULTS | {"min_epochs": 4, "max_epochs": 10, "patience": 1}
    st = state()
    assert next_phase(st, 3, 0.1, plan) == "none"


def test_survivors_keep_close_arm_drop_clear_loser():
    lead = [1.0] * 50 + [0.0] * 50
    close = [1.0] * 49 + [0.0] * 51
    far = [0.0] * 100
    kept, info = survivors({"a": lead, "b": close, "c": far}, keep=2, drop_p=0.9)
    assert kept == ["a", "b"] and info["leader"] == "a"
    kept, _ = survivors({"a": lead, "c": far}, keep=2, drop_p=0.9)
    assert kept == ["a"]


def test_metric_basics():
    assert chrf("Attention은 가중합이다", "Attention은 가중합이다") > 0.99
    assert chrf("", "abc") == 0.0
    assert key_point_coverage("Query와 Key의 내적", ["Query와 Key 내적"]) > 0.7
    refs = [{"id": "a", "reference": "0.5다.", "key_points": ["0.5"],
             "question_type": "calculation", "clean": True},
            {"id": "b", "reference": "아니다. 다르다.", "key_points": ["다르다"],
             "question_type": "judgment", "clean": False}]
    m, per = summarize({"a": "0.5이다.", "b": "아니다. 다르다."}, refs)
    assert m["calculation_number_hit"] == 1.0 and m["judgment_verdict_first"] == 1.0
    assert set(per) == {"a", "b"} and "proxy_clean" in m


def test_paired_bootstrap_direction():
    t = paired_bootstrap([1.0] * 30, [0.0] * 30)
    assert t["p_a_better"] == 1.0 and t["diff"] == 30


def test_select_import_never_overwrites(tmp_path, monkeypatch):
    import zipfile

    import ktide.train.select as sel

    monkeypatch.setattr(sel, "REPO_ROOT", tmp_path)
    z = tmp_path / "r.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("candidates/c1/run/r1/answers.json", "[1]")
        f.writestr("candidates/c1/package/export_report.json", "{}")
        f.writestr("train/decisions.json", "{}")
    made = sel.import_zip(z, "exp")
    assert made == [tmp_path / "runs/exp/c1/r1"]
    assert (tmp_path / "runs/exp/c1/r1/answers.json").read_text() == "[1]"
    (tmp_path / "runs/exp/c1/r1/answers.json").write_text("[2]")
    assert sel.import_zip(z, "exp") == []
    assert (tmp_path / "runs/exp/c1/r1/answers.json").read_text() == "[2]"
