# mypy: ignore-errors
"""Torch model and training loop for the OmniDNA multi-head taxonomy stage (E0).

Ported from
[spikes/omni_finetuning/omni20/training](../../../../spikes/omni_finetuning/omni20/training).
This module imports torch/transformers at import time (``accelerate`` is imported
lazily inside :func:`train_model`) and is therefore loaded lazily by
:func:`taxonomy_classifier_mlops.training.pipeline.run_training`.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .pipeline import (
    IGNORE_INDEX,
    RANK_ORDER,
    read_taxonomy_rows,
    resolution_level,
    resolve_cleaner,
)

if TYPE_CHECKING:  # Accelerator is instantiated only inside train_model (lazy import there).
    from accelerate import Accelerator

logger = logging.getLogger(__name__)

# Pinned Hugging Face revisions for the OmniDNA remote-code models. Pinning the
# revision makes runs reproducible and avoids silently downloading updated (and
# potentially malicious) `trust_remote_code` files on every run. Extend this map
# when adding encoders. Unknown model names are rejected (fail-closed).
_PINNED_REVISIONS: dict[str, str] = {
    "zehui127/Omni-DNA-20M": "3b64e6a5ed6c8f72bad76823ce728b3045243026",
    "zehui127/Omni-DNA-60M": "102b3a1e680de50b7e613cb66a19f7d16b185653",
}


def _unwrap_model_for_state(accelerator: Accelerator, model: nn.Module) -> nn.Module:
    """Return the base model without requiring optional DeepSpeed/Apex imports.

    `accelerator.unwrap_model()` can import DeepSpeed at call time to test wrapper
    types, which crashes in environments with incompatible optional deps. Fall back
    to a generic `.module` unwrap chain when that happens.
    """
    try:
        return accelerator.unwrap_model(model)
    except Exception as exc:  # pragma: no cover - environment-specific optional deps
        logger.warning(
            "accelerator.unwrap_model failed (%s); falling back to generic module unwrap",
            exc,
        )
        base = model
        while hasattr(base, "module"):
            base = getattr(base, "module")
        return base


def _pinned_revision(model_name: str) -> str:
    """Return the pinned Hub revision for a known encoder.

    Fail closed for unknown models to avoid running `trust_remote_code=True`
    against an unpinned latest revision.
    """
    return _resolve_revision(model_name, allow_unpinned_remote_code=False)


def _resolve_revision(model_name: str, *, allow_unpinned_remote_code: bool) -> str | None:
    """Resolve a model revision under a default-deny trust_remote_code policy.

    Known models must be pinned. Unknown models are rejected unless
    ``allow_unpinned_remote_code`` is explicitly enabled.
    """
    revision = _PINNED_REVISIONS.get(model_name)
    if revision is not None:
        return revision
    if allow_unpinned_remote_code:
        logger.warning(
            "allow_unpinned_remote_code=True for model %s; loading trust_remote_code "
            "from latest Hub revision (unpinned).",
            model_name,
        )
        return None
    allowed = ", ".join(sorted(_PINNED_REVISIONS))
    raise ValueError(
        "No pinned revision configured for model "
        f"{model_name!r}. Add it to _PINNED_REVISIONS or set allow_unpinned_remote_code=true "
        "to acknowledge unpinned remote code. "
        f"Allowed pinned models: {allowed}"
    )


def _apply_olmo_patches() -> None:
    """Apply compatibility monkeypatches for the OLMo-based OmniDNA backbone."""
    base = transformers.modeling_utils.PreTrainedModel
    if not hasattr(base, "all_tied_weights_keys"):
        base.all_tied_weights_keys = property(lambda self: {})

    # OmniDNA's `model.safetensors` was uploaded without a `__metadata__` header,
    # so `safe_open(...).metadata()` returns None and the transformers loader
    # crashes on `metadata.get("format")`. Wrap safe_open so a missing header is
    # treated as a PyTorch checkpoint (which it is).
    mu = transformers.modeling_utils
    if not getattr(mu, "_olmo_safe_open_patched", False):
        _orig_safe_open = mu.safe_open

        class _SafeOpenNoneMetadata:
            def __init__(self, *args, **kwargs):
                self._inner_cm = _orig_safe_open(*args, **kwargs)
                self._inner = None

            def __enter__(self):
                self._inner = self._inner_cm.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner_cm.__exit__(*exc)

            def metadata(self):
                md = self._inner.metadata()
                return md if md is not None else {"format": "pt"}

            def __getattr__(self, name):
                return getattr(self._inner, name)

        mu.safe_open = _SafeOpenNoneMetadata
        mu._olmo_safe_open_patched = True

    if hasattr(base, "_patched_for_olmo") or not hasattr(base, "_finalize_load_state_dict"):
        return
    original_finalize = base._finalize_load_state_dict

    @classmethod
    def patched_finalize(cls, model, load_config, load_info):
        original_tie_weights = cls.tie_weights

        def safe_tie_weights(self, *args, **kwargs):
            sig = inspect.signature(original_tie_weights)
            has_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            valid = (
                kwargs if has_kwargs else {k: v for k, v in kwargs.items() if k in sig.parameters}
            )
            return original_tie_weights(self, *args, **valid)

        cls.tie_weights = safe_tie_weights
        if hasattr(original_finalize, "__func__"):
            return original_finalize.__func__(cls, model, load_config, load_info)
        return original_finalize(model, load_config, load_info)

    base._finalize_load_state_dict = patched_finalize
    base._patched_for_olmo = True


# Sentinel distinguishing "caller did not specify a revision" (resolve it below) from an
# explicit ``None`` (an intentionally unpinned encoder, e.g. one trained under
# allow_unpinned_remote_code=True). ``None`` is itself a valid revision value, so a plain
# default cannot express the difference.
_UNSET_REVISION: object = object()


class MultiHeadTaxonomyModel(nn.Module):
    """Shared OmniDNA encoder with one classification head per taxonomy rank."""

    def __init__(
        self,
        encoder_name: str,
        num_classes_per_level: dict[str, int],
        dropout: float = 0.1,
        freeze_encoder: bool = False,
        ranks: tuple[str, ...] | None = None,
        allow_unpinned_remote_code: bool = False,
        revision: str | None | object = _UNSET_REVISION,
    ) -> None:
        super().__init__()
        self.ranks = ranks or RANK_ORDER
        _apply_olmo_patches()
        # Load the encoder at the exact revision the caller asks for. Inference passes the
        # revision persisted in the checkpoint (which may be ``None`` for an encoder trained
        # under allow_unpinned_remote_code=True), so serving reproduces training's encoder
        # exactly. When unspecified, resolve it under the trust_remote_code policy.
        if revision is _UNSET_REVISION:
            revision = _resolve_revision(
                encoder_name, allow_unpinned_remote_code=allow_unpinned_remote_code
            )
        logger.info("Loading encoder: %s (revision=%s)", encoder_name, revision)
        try:
            self.encoder = AutoModel.from_pretrained(
                encoder_name, revision=revision, trust_remote_code=True
            )
        except Exception as exc:  # pragma: no cover - depends on remote weights
            logger.warning("AutoModel failed (%s); trying sequence-classification base", exc)
            temp = AutoModelForSequenceClassification.from_pretrained(
                encoder_name, num_labels=2, revision=revision, trust_remote_code=True
            )
            self.encoder = getattr(temp, "model", getattr(temp, "base_model", temp))

        self.encoder.eval()
        with torch.no_grad():
            device = next(self.encoder.parameters()).device
            dummy = torch.ones(1, 16, dtype=torch.long, device=device)
            outputs = self.encoder(input_ids=dummy, attention_mask=dummy)
            hidden = getattr(outputs, "last_hidden_state", None)
            self.hidden_size = (hidden if hidden is not None else outputs[0]).shape[-1]
        logger.info("Detected encoder hidden size: %d", self.hidden_size)

        if freeze_encoder:
            logger.info("Freezing encoder weights")
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.num_classes = num_classes_per_level
        self.heads = nn.ModuleDict()
        for rank in self.ranks:
            if rank in num_classes_per_level:
                self.heads[rank] = nn.Sequential(
                    nn.LayerNorm(self.hidden_size),
                    nn.Dropout(dropout),
                    nn.Linear(self.hidden_size, self.hidden_size),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.hidden_size, num_classes_per_level[rank]),
                )

    def forward(self, input_ids, attention_mask) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = getattr(outputs, "last_hidden_state", None)
        hidden = hidden if hidden is not None else outputs[0]
        mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return {rank: head(pooled) for rank, head in self.heads.items()}


class TaxonomyDataset(Dataset):
    """Tokenized dataset with resolution-aware per-rank masking."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        tokenizer,
        label_encoders: dict[str, dict[str, int]],
        max_seq_length: int = 512,
        cleaner=None,
        ranks: tuple[str, ...] | None = None,
        include_labels: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.ranks = ranks or RANK_ORDER
        self.include_labels = include_labels
        self.sequences = [row.get("sequence", "") for row in rows]
        self.resolution: list[str] = []
        self.labels: dict[str, list[int]] = {}
        if include_labels:
            self.resolution = [resolution_level(row, cleaner, ranks=self.ranks) for row in rows]
            self.labels = {rank: [] for rank in self.ranks}
            for row in rows:
                for rank in self.ranks:
                    encoder = label_encoders.get(rank)
                    value = row.get(rank, "").strip()
                    if encoder and value:
                        self.labels[rank].append(encoder.get(value, IGNORE_INDEX))
                    else:
                        self.labels[rank].append(IGNORE_INDEX)
        logger.info("Loaded %d sequences", len(self.sequences))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.sequences[idx][: self.max_seq_length]
        encoded = self.tokenizer(
            seq,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        if not self.include_labels:
            return item

        res_idx = self.ranks.index(self.resolution[idx])
        for i, rank in enumerate(self.ranks):
            item[f"label_{rank}"] = torch.tensor(self.labels[rank][idx], dtype=torch.long)
            item[f"mask_{rank}"] = torch.tensor(1.0 if i <= res_idx else 0.0)
        return item


class MultiTaskLoss(nn.Module):
    """Resolution-aware, availability-weighted cross-entropy across ranks."""

    def __init__(
        self,
        rank_weights: dict[str, float],
        label_smoothing: float = 0.1,
        ranks: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.rank_weights = rank_weights
        self.label_smoothing = label_smoothing
        self.ranks = ranks or RANK_ORDER

    def forward(self, logits, targets, masks) -> tuple[torch.Tensor, dict[str, float]]:
        device = next(iter(logits.values())).device if logits else torch.device("cpu")
        total = torch.tensor(0.0, device=device, requires_grad=True)
        components: dict[str, float] = {}
        for rank in self.ranks:
            if rank not in logits or rank not in targets:
                continue
            valid = (targets[rank] != IGNORE_INDEX).float() * masks.get(
                rank, torch.ones_like(targets[rank], dtype=torch.float)
            )
            if valid.sum() == 0:
                continue
            ce = F.cross_entropy(
                logits[rank],
                targets[rank].clamp(min=0),
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            masked = (ce * valid).sum() / valid.sum().clamp(min=1)
            total = total + masked * self.rank_weights.get(rank, 1.0)
            components[rank] = masked.item()
        components["total"] = total.item()
        return total, components


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


def _batch_targets_masks(batch, ranks):
    targets, masks = {}, {}
    for rank in ranks:
        if f"label_{rank}" in batch:
            targets[rank] = batch[f"label_{rank}"]
            masks[rank] = batch.get(
                f"mask_{rank}", torch.ones_like(targets[rank], dtype=torch.float)
            )
    return targets, masks


def _train_epoch(model, loader, loss_fn, optimizer, scheduler, accelerator, epoch, ranks) -> float:
    model.train()
    total, count = 0.0, 0
    for batch in tqdm(loader, desc=f"Epoch {epoch}"):
        with accelerator.accumulate(model):
            logits = model(batch["input_ids"], batch["attention_mask"])
            targets, masks = _batch_targets_masks(batch, ranks)
            loss, components = loss_fn(logits, targets, masks)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += components["total"]
            count += 1
    return total / max(count, 1)


@torch.no_grad()
def _evaluate(model, loader, loss_fn, ranks) -> dict[str, float]:
    model.eval()
    total, count = 0.0, 0
    preds = {rank: [] for rank in ranks}
    trues = {rank: [] for rank in ranks}
    valids = {rank: [] for rank in ranks}
    for batch in tqdm(loader, desc="Evaluating"):
        logits = model(batch["input_ids"], batch["attention_mask"])
        targets, masks = _batch_targets_masks(batch, ranks)
        loss, _ = loss_fn(logits, targets, masks)
        total += loss.item()
        count += 1
        for rank in ranks:
            if rank in logits:
                preds[rank].append(logits[rank].argmax(dim=-1).cpu())
                trues[rank].append(targets[rank].cpu())
                valids[rank].append(masks[rank].cpu())
    metrics = {"val_loss": total / max(count, 1)}
    for rank in ranks:
        if not preds[rank]:
            continue
        y_pred = torch.cat(preds[rank])
        y_true = torch.cat(trues[rank])
        keep = torch.cat(valids[rank]).bool() & (y_true != IGNORE_INDEX)
        if keep.sum() == 0:
            continue
        yp = y_pred[keep].numpy()
        yt = y_true[keep].numpy()
        metrics[f"f1_{rank}"] = float(f1_score(yt, yp, average="macro", zero_division=0))
        metrics[f"accuracy_{rank}"] = float((yp == yt).mean())
    return metrics


def _set_seed(seed: int) -> None:
    """Seed all RNGs and force deterministic cuDNN for reproducible training.

    ``torch.manual_seed`` alone leaves numpy, Python ``random`` and the CUDA RNGs
    unseeded, so DataLoader shuffling/workers and any numpy ops would vary run to
    run even with a fixed ``seed``.
    """
    # PYTHONHASHSEED only affects hash randomization when it is set before the interpreter
    # starts, so setting it here would be a no-op; it must be exported in the job/component
    # environment to take effect.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    """Seed torch/numpy/random inside each DataLoader worker for reproducible loading."""
    worker_seed = torch.initial_seed() % 2**32
    torch.manual_seed(worker_seed)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _save_checkpoint(
    path: Path,
    *,
    accelerator,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_f1: float,
    best_epoch: int,
    epochs_without_improvement: int,
    history: list[dict[str, float | int]],
) -> None:
    """Atomically persist full training state so a preempted run can resume.

    Written once per completed epoch to ``output_dir/checkpoint.pt``. On
    low-priority (preemptible) nodes this lets a rescheduled job continue from the
    last completed epoch instead of restarting from scratch (Decision D6 /
    FEAT-1.3). Requires the output to be a persistent (rw_mount) location so the
    file survives node reclamation.
    """
    if not accelerator.is_main_process:
        return
    state = {
        "epoch": epoch,
        "model_state_dict": _unwrap_model_for_state(accelerator, model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_f1": best_f1,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    # Persist AMP/GradScaler state so a resumed run keeps its loss-scaling schedule; without
    # this the scaler restarts cold and can trigger inf/nan skips right after resume.
    scaler = getattr(accelerator, "scaler", None)
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic on the same filesystem; avoids a half-written checkpoint


def _load_checkpoint(path: Path, *, accelerator, model, optimizer, scheduler) -> dict:
    """Restore training + RNG state from a checkpoint; return resume bookkeeping."""
    # nosec B614 - trusted local checkpoint written by _save_checkpoint; stores pickled
    # RNG state, so weights_only=True cannot be used. Pass weights_only=False explicitly so
    # behaviour is identical across torch versions (the default flipped to True in torch 2.6).
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # nosec B614
    _unwrap_model_for_state(accelerator, model).load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    # Restore AMP/GradScaler state when both the checkpoint and the current run use it.
    scaler = getattr(accelerator, "scaler", None)
    scaler_state = ckpt.get("scaler_state_dict")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    # Restore only the RNG substreams present: older/partial checkpoints may omit keys, so
    # read defensively instead of indexing (which would KeyError).
    rng = ckpt.get("rng_state") or {}
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return {
        "start_epoch": ckpt["epoch"] + 1,
        "best_f1": ckpt["best_f1"],
        "best_epoch": ckpt["best_epoch"],
        "epochs_without_improvement": ckpt["epochs_without_improvement"],
        "history": ckpt["history"],
    }


def train_model(
    *,
    data: Path,
    train_ids: Path,
    val_ids: Path,
    train_rows: list[dict[str, str]] | None = None,
    val_rows: list[dict[str, str]] | None = None,
    params,
    output_dir: Path,
    label_encoders: dict[str, dict[str, int]],
    rank_weights: dict[str, float],
    preprocessing: dict | None = None,
) -> None:
    """Run the E0 fine-tuning loop and save the best model and history."""
    if params.encoder_mode == "lora":
        raise NotImplementedError("encoder_mode 'lora' is not ported yet (E1 work)")

    _set_seed(params.seed)
    effective_mixed_precision = params.mixed_precision
    if effective_mixed_precision in {"fp16", "bf16"} and not torch.cuda.is_available():
        logger.warning(
            "Mixed precision %s requested but CUDA is unavailable; falling back to 'no'.",
            effective_mixed_precision,
        )
        effective_mixed_precision = "no"

    # Lazy import keeps the heavy `accelerate` dependency off this module's import path, so the
    # checkpoint/resume helpers stay importable (and unit-testable) in environments that have
    # torch but not accelerate (e.g. the dev container).
    from accelerate import Accelerator

    accelerator = Accelerator(
        mixed_precision=effective_mixed_precision,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
    )
    logger.info(
        "Device: %s, mixed precision requested=%s effective=%s",
        accelerator.device,
        params.mixed_precision,
        effective_mixed_precision,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        params.model_name,
        revision=_resolve_revision(
            params.model_name,
            allow_unpinned_remote_code=params.allow_unpinned_remote_code,
        ),
        trust_remote_code=True,
    )
    cleaner = resolve_cleaner(preprocessing)
    ranks = tuple(params.taxonomic_levels)

    # Reuse rows loaded by run_training to avoid duplicate TSV parsing; keep a
    # fallback path so train_model remains callable directly.
    if train_rows is None:
        train_rows = read_taxonomy_rows(data, train_ids, cleaner=cleaner, ranks=ranks)
    if val_rows is None:
        val_rows = read_taxonomy_rows(data, val_ids, cleaner=cleaner, ranks=ranks)

    train_ds = TaxonomyDataset(
        train_rows,
        tokenizer,
        label_encoders,
        params.max_seq_length,
        cleaner=cleaner,
        ranks=ranks,
    )
    val_ds = TaxonomyDataset(
        val_rows,
        tokenizer,
        label_encoders,
        params.max_seq_length,
        cleaner=cleaner,
        ranks=ranks,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=params.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=params.num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_seed_worker,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params.batch_size,
        shuffle=False,
        collate_fn=_collate,
        num_workers=params.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
    )

    num_classes = {rank: len(enc) for rank, enc in label_encoders.items()}
    finest_rank = ranks[-1]
    if finest_rank not in num_classes:
        raise ValueError(
            "Finest configured rank has no classification head; " f"rank={finest_rank!r}."
        )
    model = MultiHeadTaxonomyModel(
        encoder_name=params.model_name,
        num_classes_per_level=num_classes,
        dropout=params.dropout,
        freeze_encoder=params.encoder_mode == "frozen",
        ranks=ranks,
        allow_unpinned_remote_code=params.allow_unpinned_remote_code,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Trainable params: %d / %d", trainable, total_params)

    loss_fn = MultiTaskLoss(
        rank_weights=rank_weights, label_smoothing=params.label_smoothing, ranks=ranks
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=params.learning_rate,
        weight_decay=params.weight_decay,
    )
    steps = len(train_loader) * params.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * params.warmup_ratio), steps)
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    if getattr(params, "checkpoint_interval_steps", 0) > 0:
        raise NotImplementedError(
            "checkpoint_interval_steps (step-level checkpointing) is not implemented; "
            "per-epoch checkpoint/resume is always on. Leave checkpoint_interval_steps=0."
        )

    checkpoint_path = output_dir / "checkpoint.pt"
    best_f1, best_epoch = float("-inf"), 0
    epochs_without_improvement = 0
    best_metric_key = f"f1_{ranks[-1]}"  # finest configured rank drives model selection
    history: list[dict[str, float | int]] = []
    start_epoch = 1
    if checkpoint_path.exists():
        resumed = _load_checkpoint(
            checkpoint_path,
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        start_epoch = resumed["start_epoch"]
        best_f1 = resumed["best_f1"]
        best_epoch = resumed["best_epoch"]
        epochs_without_improvement = resumed["epochs_without_improvement"]
        history = resumed["history"]
        logger.info(
            "Resumed from %s at epoch %d (best %s=%.4f)",
            checkpoint_path,
            start_epoch,
            best_metric_key,
            best_f1,
        )

    start = time.time()
    for epoch in range(start_epoch, params.epochs + 1):
        train_loss = _train_epoch(
            model, train_loader, loss_fn, optimizer, scheduler, accelerator, epoch, ranks
        )
        metrics = _evaluate(model, val_loader, loss_fn, ranks)
        logger.info(
            "Epoch %d: train_loss=%.4f val_loss=%.4f %s=%.4f",
            epoch,
            train_loss,
            metrics["val_loss"],
            best_metric_key,
            metrics.get(best_metric_key, 0.0),
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})

        if best_metric_key not in metrics:
            raise RuntimeError(
                f"Selection metric {best_metric_key!r} missing from validation metrics; "
                "cannot select/save best_model reliably."
            )
        selection_f1 = float(metrics[best_metric_key])
        if selection_f1 > best_f1:
            best_f1, best_epoch = selection_f1, epoch
            epochs_without_improvement = 0
            best_dir = output_dir / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)
            unwrapped = _unwrap_model_for_state(accelerator, model)
            torch.save(
                {
                    "model_state_dict": unwrapped.state_dict(),
                    "num_classes_per_level": num_classes,
                    "encoder_name": params.model_name,
                    "encoder_revision": _resolve_revision(
                        params.model_name,
                        allow_unpinned_remote_code=params.allow_unpinned_remote_code,
                    ),
                    "epoch": epoch,
                    "val_metrics": metrics,
                    "preprocessing_config": (preprocessing or {}).get("config"),
                    "preprocessing_config_hash": (preprocessing or {}).get("config_hash"),
                },
                best_dir / "model.pt",
            )
            (best_dir / "label_encoders.json").write_text(
                json.dumps(label_encoders, indent=2), encoding="utf-8"
            )
            if preprocessing is not None:
                (best_dir / "preprocessing_config.json").write_text(
                    json.dumps(preprocessing["config"], indent=2), encoding="utf-8"
                )
        else:
            epochs_without_improvement += 1

        _save_checkpoint(
            checkpoint_path,
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_f1=best_f1,
            best_epoch=best_epoch,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
        )

        if (
            params.early_stopping_patience
            and epochs_without_improvement >= params.early_stopping_patience
        ):
            logger.info(
                "Early stopping at epoch %d: no val %s improvement for %d epoch(s)",
                epoch,
                best_metric_key,
                epochs_without_improvement,
            )
            break

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    if accelerator.is_main_process and checkpoint_path.exists():
        logger.info("Retaining %s for post-run resume/debugging", checkpoint_path)
    logger.info(
        "Training complete in %.1f min; best %s=%.4f at epoch %d",
        (time.time() - start) / 60,
        best_metric_key,
        best_f1,
        best_epoch,
    )
