"""Contract tests for the optional mamba_ssm fused scan branch.

The environment that produced all reported results has no mamba_ssm, so the
fused branch must stay opt-in and be validated by a stub before real kernels
are ever enabled on GPU.
"""
import pytest
import torch

import vmlcp.model as M
from vmlcp.model import VMLCP, reference_scan


def test_default_never_calls_fused_even_if_installed(monkeypatch):
    calls = []

    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        return reference_scan(*args[:6])

    monkeypatch.setattr(M, "selective_scan_fn", stub)
    model = VMLCP(width=4, state=2)
    assert model.use_fused is False
    y = model(torch.randn(1, 7, 16, 16))
    assert y.shape == (1, 1, 16, 16)
    assert calls == []


def test_fused_requires_dependency(monkeypatch):
    monkeypatch.setattr(M, "selective_scan_fn", None)
    with pytest.raises(RuntimeError, match="mamba_ssm"):
        VMLCP(width=4, state=2, use_fused=True)


def test_fused_parity_against_reference_with_stub(monkeypatch):
    calls = []

    def stub(u, delta, A, B, C, D=None, delta_softplus=False):
        assert delta_softplus is False
        assert u.dtype == torch.float32 and u.is_contiguous()
        assert u.shape == delta.shape
        b, d, length = u.shape
        assert A.shape == (d, 2) and D.shape == (d,)
        assert B.shape == (b, 2, length) and C.shape == (b, 2, length)
        calls.append(length)
        return reference_scan(u, delta, A, B, C, D)

    monkeypatch.setattr(M, "selective_scan_fn", stub)
    torch.manual_seed(0)
    ref = VMLCP(width=4, state=2)
    fused = VMLCP(width=4, state=2, use_fused=True)
    fused.load_state_dict(ref.state_dict())
    x = torch.randn(1, 7, 16, 16)
    with torch.no_grad():
        y_ref = ref(x)
        y_fused = fused(x)
    # enc VSS: 4 scans at length (16/4)^2 = 16; deep VSS: 4 scans at (16/8)^2 = 4
    assert calls == [16] * 4 + [4] * 4
    assert torch.allclose(y_ref, y_fused, atol=1e-6)


def test_checkpoint_records_scan_backend(tmp_path, monkeypatch):
    """Old checkpoints lack use_fused and must load on the reference backend."""
    from vmlcp.cli import load

    torch.manual_seed(0)
    ref = VMLCP(width=4, state=2)
    old_path = tmp_path / "old.pt"
    torch.save(dict(model=ref.state_dict(), width=4, state=2, scale=96.0, seed=42), old_path)
    model, scale = load(old_path, torch.device("cpu"))
    assert model.use_fused is False and scale == 96.0


def test_load_can_override_old_checkpoint_to_fused(tmp_path, monkeypatch):
    """An old reference checkpoint can be forced onto fused backend (with stub)."""
    from vmlcp.cli import load

    calls = []

    def stub(u, delta, A, B, C, D=None, delta_softplus=False):
        calls.append(u.shape[-1])
        return reference_scan(u, delta, A, B, C, D)

    monkeypatch.setattr(M, "selective_scan_fn", stub)
    torch.manual_seed(0)
    ref = VMLCP(width=4, state=2)
    path = tmp_path / "ref.pt"
    torch.save(dict(model=ref.state_dict(), width=4, state=2, scale=96.0, seed=42), path)
    fused, scale = load(path, torch.device("cpu"), use_fused=True)
    assert fused.use_fused is True and scale == 96.0
    x = torch.randn(1, 7, 16, 16)
    with torch.no_grad():
        assert torch.allclose(ref(x), fused(x), atol=1e-6)
    assert calls == [16, 16, 16, 16, 4, 4, 4, 4]
