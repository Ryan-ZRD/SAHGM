from utils.runtime import build_runtime_report, resolve_backend


def test_runtime_report_contains_backend():
    report = build_runtime_report("auto")
    assert "resolved_backend" in report
    assert report["resolved_backend"] in {"torch", "mock"}


def test_force_mock_backend():
    assert resolve_backend("mock") == "mock"
