"""An unlisted but usable CUDA architecture must not silently train on CPU."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cleanrl_mappo.cli import train_routeaware as trainer


@pytest.fixture
def ada_cuda(monkeypatch):
    monkeypatch.setattr(trainer.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer.torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(trainer.torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_86"])
    monkeypatch.setattr(trainer.torch.cuda, "get_device_name", lambda index: "RTX 4090")
    monkeypatch.setattr(trainer.torch.random, "fork_rng", lambda devices: nullcontext())


def test_unlisted_arch_with_working_training_stays_on_cuda(monkeypatch, ada_cuda):
    calls = []
    monkeypatch.setattr(trainer, "_probe_cuda_training", lambda: calls.append(True))
    with pytest.warns(RuntimeWarning, match="probe passed; using CUDA"):
        device = trainer._resolve_training_device(SimpleNamespace(cuda=True))
    assert device.type == "cuda"
    assert calls == [True]


def test_unlisted_arch_with_failed_probe_reports_cpu(monkeypatch, ada_cuda):
    def fail():
        raise RuntimeError("no kernel image is available")
    monkeypatch.setattr(trainer, "_probe_cuda_training", fail)
    with pytest.warns(RuntimeWarning, match="CUDA training probe failed.*no kernel image"):
        device = trainer._resolve_training_device(SimpleNamespace(cuda=True))
    assert device.type == "cpu"


def test_listed_arch_does_not_need_probe(monkeypatch, ada_cuda):
    monkeypatch.setattr(trainer.torch.cuda, "get_arch_list", lambda: ["sm_89"])
    monkeypatch.setattr(trainer, "_probe_cuda_training", lambda: pytest.fail("Unexpected probe"))
    assert trainer._resolve_training_device(SimpleNamespace(cuda=True)).type == "cuda"


@pytest.mark.parametrize("requested,available", [(False, True), (True, False)])
def test_cpu_paths_do_not_probe(monkeypatch, requested, available):
    monkeypatch.setattr(trainer.torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(trainer, "_probe_cuda_training", lambda: pytest.fail("Unexpected probe"))
    if requested:
        with pytest.warns(RuntimeWarning, match="no CUDA device"):
            device = trainer._resolve_training_device(SimpleNamespace(cuda=requested))
    else:
        device = trainer._resolve_training_device(SimpleNamespace(cuda=requested))
    assert device.type == "cpu"
