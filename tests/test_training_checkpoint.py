"""Torch-only test of the checkpoint/resume state round-trip (Decision D6 / FEAT-1.3).

Skipped in CI-light (no torch). Exercises ``_save_checkpoint`` / ``_load_checkpoint``
directly with a throwaway model/optimizer/scheduler — no OmniDNA download — so it runs
fast on CPU and proves the state that epoch-level resume relies on (weights, optimizer,
scheduler, RNG, and resume bookkeeping) is persisted and restored losslessly.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


class _StubAccelerator:
    """Minimal stand-in for ``accelerate.Accelerator`` used by the checkpoint helpers."""

    is_main_process = True

    def unwrap_model(self, model):  # noqa: D401 - trivial passthrough
        return model


class _FailingUnwrapAccelerator(_StubAccelerator):
    """Simulate environments where accelerate unwrap triggers optional-deps crashes."""

    def unwrap_model(self, model):
        raise AttributeError("module 'torch.library' has no attribute 'custom_op'")


class _WrappedModule:
    """Lightweight wrapper exposing a `.module` attribute like DDP wrappers."""

    def __init__(self, module):
        self.module = module


def _make_trio():
    """Build a tiny model/optimizer/scheduler trio (no network, CPU-only)."""
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    return model, optimizer, scheduler


def test_checkpoint_round_trip_restores_state_and_rng(tmp_path) -> None:
    from taxonomy_classifier_mlops.training._omni_model import (
        _load_checkpoint,
        _save_checkpoint,
    )

    accelerator = _StubAccelerator()
    model, optimizer, scheduler = _make_trio()

    # One optimisation step so optimizer/scheduler state is non-trivial.
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    scheduler.step()

    checkpoint = tmp_path / "checkpoint.pt"
    history = [{"epoch": 1, "f1_genus": 0.5}]
    _save_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_f1=0.5,
        best_epoch=1,
        epochs_without_improvement=0,
        history=history,
    )
    assert checkpoint.exists()

    # The RNG draw that must come next right after the saved state.
    expected_next = torch.rand(3)

    # Fresh objects; perturb the RNG so a successful restore is observable.
    torch.manual_seed(12345)
    model2, optimizer2, scheduler2 = _make_trio()
    resumed = _load_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=model2,
        optimizer=optimizer2,
        scheduler=scheduler2,
    )

    # Resume bookkeeping: training continues at the next epoch with the same tracking.
    assert resumed["start_epoch"] == 2
    assert resumed["best_f1"] == 0.5
    assert resumed["best_epoch"] == 1
    assert resumed["epochs_without_improvement"] == 0
    assert resumed["history"] == history

    # Model weights restored exactly.
    for key, tensor in model.state_dict().items():
        assert torch.equal(model2.state_dict()[key], tensor)

    # Optimizer and scheduler state restored.
    assert optimizer2.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert scheduler2.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]

    # RNG restored: the next draw matches what followed the checkpoint, so a resumed
    # run continues the exact random stream instead of diverging.
    assert torch.equal(torch.rand(3), expected_next)


def test_resume_keeps_shuffled_epoch_order_continuous(tmp_path) -> None:
    from taxonomy_classifier_mlops.training._omni_model import (
        _load_checkpoint,
        _save_checkpoint,
    )

    def _epoch_order(loader) -> list[int]:
        order: list[int] = []
        for batch in loader:
            order.extend(int(x) for x in batch.tolist())
        return order

    accelerator = _StubAccelerator()
    model, optimizer, scheduler = _make_trio()
    checkpoint = tmp_path / "checkpoint.pt"
    seed = 777
    dataset = torch.arange(24)

    # Baseline uninterrupted run: capture epoch-1 and epoch-2 shuffled orders.
    torch.manual_seed(seed)
    baseline_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )
    baseline_epoch1 = _epoch_order(baseline_loader)
    _save_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_f1=0.0,
        best_epoch=1,
        epochs_without_improvement=0,
        history=[{"epoch": 1}],
    )
    baseline_epoch2 = _epoch_order(baseline_loader)

    # Simulated restart: DataLoader is created before checkpoint restore, matching
    # train_model; restored global torch RNG must still drive epoch-2 shuffle.
    torch.manual_seed(seed)
    resumed_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )
    resumed_epoch1 = _epoch_order(resumed_loader)
    torch.manual_seed(seed + 1)  # perturb RNG so checkpoint restore effect is visible
    model2, optimizer2, scheduler2 = _make_trio()
    _load_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=model2,
        optimizer=optimizer2,
        scheduler=scheduler2,
    )
    resumed_epoch2 = _epoch_order(resumed_loader)

    assert resumed_epoch1 == baseline_epoch1
    assert resumed_epoch2 == baseline_epoch2


def test_pinned_revision_rejects_unknown_model_name() -> None:
    from taxonomy_classifier_mlops.training._omni_model import _pinned_revision

    with pytest.raises(ValueError, match="No pinned revision configured"):
        _pinned_revision("example/unknown-model")


def test_resolve_revision_unknown_requires_explicit_opt_in() -> None:
    from taxonomy_classifier_mlops.training._omni_model import _resolve_revision

    with pytest.raises(ValueError, match="No pinned revision configured"):
        _resolve_revision("example/unknown-model", allow_unpinned_remote_code=False)


def test_resolve_revision_unknown_allows_unpinned_when_opted_in() -> None:
    from taxonomy_classifier_mlops.training._omni_model import _resolve_revision

    assert _resolve_revision("example/unknown-model", allow_unpinned_remote_code=True) is None


def test_taxonomy_dataset_inference_mode_emits_inputs_only() -> None:
    from taxonomy_classifier_mlops.training._omni_model import TaxonomyDataset, _collate

    class _DummyTokenizer:
        def __call__(self, *_args, **kwargs):
            max_length = kwargs["max_length"]
            return {
                "input_ids": torch.ones((1, max_length), dtype=torch.long),
                "attention_mask": torch.ones((1, max_length), dtype=torch.long),
            }

    rows = [{"id": "x", "sequence": "ACGT", "phylum": "Arthropoda"}]
    dataset = TaxonomyDataset(
        rows,
        _DummyTokenizer(),
        label_encoders={"phylum": {"Arthropoda": 0}},
        max_seq_length=8,
        ranks=("phylum",),
        include_labels=False,
    )
    item = dataset[0]

    assert set(item) == {"input_ids", "attention_mask"}
    batch = _collate([item, item])
    assert set(batch) == {"input_ids", "attention_mask"}
    assert batch["input_ids"].shape == (2, 8)


def test_checkpoint_helpers_fallback_when_accelerator_unwrap_fails(tmp_path) -> None:
    from taxonomy_classifier_mlops.training._omni_model import _load_checkpoint, _save_checkpoint

    accelerator = _FailingUnwrapAccelerator()
    base_model, optimizer, scheduler = _make_trio()
    wrapped_model = _WrappedModule(base_model)
    checkpoint = tmp_path / "checkpoint.pt"

    _save_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=wrapped_model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_f1=0.1,
        best_epoch=1,
        epochs_without_improvement=0,
        history=[{"epoch": 1}],
    )

    reloaded_base, optimizer2, scheduler2 = _make_trio()
    reloaded_wrapped = _WrappedModule(reloaded_base)
    resumed = _load_checkpoint(
        checkpoint,
        accelerator=accelerator,
        model=reloaded_wrapped,
        optimizer=optimizer2,
        scheduler=scheduler2,
    )

    assert resumed["start_epoch"] == 2
    for key, tensor in base_model.state_dict().items():
        assert torch.equal(reloaded_base.state_dict()[key], tensor)
