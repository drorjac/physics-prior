"""The device choice must never silently change the arithmetic.

There is one real trap here: MPS has no float64 kernels, so selecting it
demotes the package to single precision whether or not that was intended --
and the physics terms take SECOND derivatives, which is exactly where single
precision hurts. `resolve()` returns the dtype alongside the device so that
demotion cannot happen unannounced.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physprior.methods import device  # noqa: E402


def test_available_reports_this_machine():
    have = device.available()
    assert have["cpu"] is True
    assert set(have) == {"cuda", "mps", "cpu", "threads"}
    assert have["threads"] >= 1


def test_default_is_float64():
    """Every number in results/ was produced in double precision."""
    _, dtype = device.resolve("cpu")
    assert dtype is torch.float64


def test_unavailable_device_warns_and_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(UserWarning, match="cuda requested"):
        dev, dtype = device.resolve("cuda")
    assert dev.type == "cpu"
    assert dtype is torch.float64


def test_mps_forces_float32_and_says_so(monkeypatch):
    """Not a preference -- MPS cannot do float64 at all.

    The warning quotes the MEASURED cost (~2e-08 relative, tools/device_precision.py)
    rather than an argument about digit counts: an earlier version reasoned
    that a float32 second derivative "loses half its digits" and concluded
    the GPU was unsafe here, which the measurement contradicted.
    """
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setenv("PHYSPRIOR_DTYPE", "float64")
    with pytest.warns(UserWarning, match=r"does not support float64"):
        dev, dtype = device.resolve("mps")
    assert dev.type == "mps"
    assert dtype is torch.float32


def test_dtype_can_be_traded_deliberately(monkeypatch):
    monkeypatch.setenv("PHYSPRIOR_DTYPE", "float32")
    _, dtype = device.resolve("cpu")
    assert dtype is torch.float32


def test_env_selects_the_device(monkeypatch):
    monkeypatch.setenv("PHYSPRIOR_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    dev, _ = device.resolve()
    assert dev.type == "cpu", "PHYSPRIOR_DEVICE must beat autodetection"


def test_describe_is_a_single_line():
    line = device.describe()
    assert "\n" not in line
    assert "device=" in line and "dtype=" in line


def test_info_reports_the_device(capsys):
    from physprior.cli import main

    assert main(["info"]) == 0
    assert "torch" in capsys.readouterr().out


def test_short_path_survives_a_redirected_output_dir(tmp_path, monkeypatch):
    """A redirected output directory must not crash the generator.

    Every output dir here is env-overridable, and `Path.relative_to` raises
    when the target is outside the root -- so printing "wrote <path>" blew up
    AFTER the work was done. Found by running `physprior neglected --quick`
    with PHYSPRIOR_RESULTS_DIR pointed at a scratch directory.
    """
    from physprior.config import get_settings, short_path

    inside = get_settings().results_dir / "headline.json"
    assert not str(short_path(inside)).startswith("/")
    outside = tmp_path / "elsewhere" / "out.csv"
    assert short_path(outside) == str(outside)


def test_training_device_is_the_cpu_unless_asked(monkeypatch):
    monkeypatch.delenv("PHYSPRIOR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert device.training_device(torch.float64).type == "cpu"
    monkeypatch.setenv("PHYSPRIOR_DEVICE", "cuda")
    assert device.training_device(torch.float64).type == "cuda"


def test_training_device_never_demotes_float64_to_reach_mps(monkeypatch):
    monkeypatch.setenv("PHYSPRIOR_DEVICE", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert device.training_device(torch.float32).type == "mps"
    with pytest.warns(UserWarning, match="no float64"):
        assert device.training_device(torch.float64).type == "cpu"
