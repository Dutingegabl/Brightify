import inspect
import json

from brightify.kds_runs import KDSRunner


def test_kdsrunner_start_saves_and_resumes_configuration(tmp_path, monkeypatch):
    calls = []

    def fake_execute(runner, **comparison):
        calls.append((runner.workers, comparison))
        runner.result = {"name": runner.name}
        return runner.result

    monkeypatch.setattr(KDSRunner, "_execute", fake_execute)
    runner = KDSRunner(
        reference_mcpl=tmp_path / "input.mcpl",
        run_dir=tmp_path / "run",
        sample_sizes=(10,),
        columns=("ekin", "x"),
        metrics=("wasserstein",),
        scaling_factor=2.0,
        normalize_01=True,
        pivot_as_q=False,
        rng=7,
        verbose=True,
    )

    assert tuple(inspect.signature(runner.start).parameters) == ("workers",)
    runner.start(workers=2)
    info_path = tmp_path / "run" / "run_info.json"
    saved = json.loads(info_path.read_text(encoding="utf-8"))
    assert saved["parameters"]["workers"] == 2
    assert saved["parameters"]["comparison"]["metrics"] == ["wasserstein"]
    assert calls[0] == (
        2,
        {
            "columns": ("ekin", "x"),
            "metrics": ("wasserstein",),
            "scaling_factor": 2.0,
            "normalize_01": True,
            "pivot_as_q": False,
            "rng": 7,
            "verbose": True,
        },
    )

    resumed = KDSRunner.start(info_path, workers=4)
    assert resumed == {"name": "run"}
    assert calls[1] == (
        4,
        {
            "columns": ["ekin", "x"],
            "metrics": ["wasserstein"],
            "scaling_factor": 2.0,
            "normalize_01": True,
            "pivot_as_q": False,
            "rng": 7,
            "verbose": True,
        },
    )
