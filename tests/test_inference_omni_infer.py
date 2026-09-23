"""Torch-only tests for the heavy inference scorer.

These tests exercise :func:`taxonomy_classifier_mlops.inference._omni_infer.score_rows`
without downloading remote models by monkeypatching tokenizer/model construction.
"""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.pipelines.contracts import PredictionRecord

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


def test_score_rows_emits_model_source_and_ground_truth(monkeypatch, tmp_path) -> None:
    from taxonomy_classifier_mlops.inference import _omni_infer as infer

    # Minimal checkpoint payload consumed by score_rows.
    torch.save(
        {
            "encoder_name": "zehui127/Omni-DNA-20M",
            "num_classes_per_level": {"genus": 2},
            "model_state_dict": {"stub": torch.tensor(1)},
        },
        tmp_path / "model.pt",
    )

    class _DummyTokenizer:
        def __call__(self, *_args, **kwargs):
            max_length = kwargs["max_length"]
            return {
                "input_ids": torch.ones((1, max_length), dtype=torch.long),
                "attention_mask": torch.ones((1, max_length), dtype=torch.long),
            }

    class _FakeModel:
        def __init__(self, **_kwargs):
            self._loaded = None

        def load_state_dict(self, state_dict):
            self._loaded = state_dict

        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            del attention_mask
            batch_size = input_ids.shape[0]
            # Always predict class index 1 -> "Aedes" using encoders below.
            logits = torch.tensor([[0.1, 1.2]], dtype=torch.float32).repeat(batch_size, 1)
            return {"genus": logits}

    monkeypatch.setattr(infer.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _DummyTokenizer())
    monkeypatch.setattr(infer, "MultiHeadTaxonomyModel", _FakeModel)

    rows = [
        {"id": "r1", "sequence": "ACGT", "genus": "Aedes"},
        {"id": "r2", "sequence": "TGCA", "genus": "Culex"},
    ]
    label_encoders = {"genus": {"Culex": 0, "Aedes": 1}}

    records = infer.score_rows(
        model_dir=tmp_path,
        model_source="azureml:h3-model:7",
        rows=rows,
        label_encoders=label_encoders,
        ranks=("genus",),
        max_seq_length=8,
        batch_size=2,
    )

    assert len(records) == 2
    assert records[0].id == "r1"

    fields = PredictionRecord.model_fields
    if "predicted_taxonomy" in fields:
        assert records[0].predicted_taxonomy["genus"] == "Aedes"
        assert records[0].ground_truth_taxonomy["genus"] == "Aedes"
        if "source" in fields:
            assert records[0].source == "azureml:h3-model:7"
    else:
        assert records[0].taxonomy["genus"] == "Aedes"
        assert records[0].source == "azureml:h3-model:7"


def test_score_rows_uses_saved_encoder_revision_for_unpinned_model(monkeypatch, tmp_path) -> None:
    """A model trained under the unpinned opt-in (encoder not in the pinned allowlist) loads
    via the revision persisted in the checkpoint, instead of re-deriving a pinned revision
    (which would raise for an unknown encoder name)."""
    from taxonomy_classifier_mlops.inference import _omni_infer as infer

    torch.save(
        {
            "encoder_name": "example/unknown-encoder",
            "encoder_revision": None,  # explicitly unpinned at train time
            "num_classes_per_level": {"genus": 2},
            "model_state_dict": {"stub": torch.tensor(1)},
        },
        tmp_path / "model.pt",
    )

    seen: dict[str, object] = {}

    def _record_from_pretrained(name, **kwargs):
        seen["name"] = name
        seen["revision"] = kwargs.get("revision")

        class _Tok:
            def __call__(self, *_a, **k):
                length = k["max_length"]
                return {
                    "input_ids": torch.ones((1, length), dtype=torch.long),
                    "attention_mask": torch.ones((1, length), dtype=torch.long),
                }

        return _Tok()

    class _FakeModel:
        def __init__(self, **_kwargs):
            pass

        def load_state_dict(self, _state_dict):
            return None

        def to(self, _device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            del attention_mask
            return {"genus": torch.tensor([[0.1, 1.2]]).repeat(input_ids.shape[0], 1)}

    monkeypatch.setattr(infer.AutoTokenizer, "from_pretrained", _record_from_pretrained)
    monkeypatch.setattr(infer, "MultiHeadTaxonomyModel", _FakeModel)

    records = infer.score_rows(
        model_dir=tmp_path,
        model_source="azureml:h3-model:1",
        rows=[{"id": "r1", "sequence": "ACGT", "genus": "Aedes"}],
        label_encoders={"genus": {"Culex": 0, "Aedes": 1}},
        ranks=("genus",),
        max_seq_length=8,
        batch_size=1,
    )

    assert len(records) == 1
    # Used the persisted (unpinned) revision, not a re-derived pinned one.
    assert seen["name"] == "example/unknown-encoder"
    assert seen["revision"] is None
