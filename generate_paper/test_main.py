# Copyright (c) 2026- Paschalis Bizopoulos
"""Check the segmentation loss and the generated manuscript."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from manuscript import check_pdf

import generate_paper

if TYPE_CHECKING:
    import pytest


_EXPECTED_MS_PDF_SHA256 = (
    "342a87aabf0721f6d9fab2cca833bc5f71508536a5442e83a95b1412ba6db948"
)


def test_manuscript_pdf_should_match_the_expected_sha256_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate the manuscript and compare its bytes with the pinned baseline."""
    output = tmp_path / generate_paper.RUNTIME_DIR.relative_to(Path.home())
    monkeypatch.setattr(generate_paper, "RUNTIME_DIR", output)
    repository = (
        "comprehensive-comparison-of-deep-learning-models-for-"
        "lung-and-covid-19-lesion-segmentation-in-ct"
    )
    pdf = tmp_path / "github.com/pbizopoulos" / repository / "generate_paper/tmp/ms.pdf"
    check_pdf(
        lambda: generate_paper.main(smoke=True), tmp_path, pdf, _EXPECTED_MS_PDF_SHA256
    )
    with (output / "keys-values.csv").open(newline="", encoding="utf-8") as stream:
        values = {row["key"]: row["value"] for row in csv.DictReader(stream)}
    for weights in ("None", "imagenet"):
        for experiment in (
            "lung-segmentation",
            "lesion-segmentation-a",
            "lesion-segmentation-b",
        ):
            architecture = values[f"{experiment}-architecture-{weights}-index-max"]
            encoder = values[f"{experiment}-encoder-{weights}-index-max"]
            if (architecture, encoder) != ("FPN", "resnet18"):
                msg = f"{experiment} ({weights}): got {architecture}-{encoder}"
                raise AssertionError(msg)


def test_soft_dice_should_pool_an_empty_and_a_nonempty_mask_in_one_batch() -> None:
    """Keep the smoothing and the gradient for predictions on background pixels."""
    prediction = torch.tensor([[0.75, 0.25], [0.5, 0.5]], requires_grad=True)
    target = torch.tensor([[True, False], [False, False]])
    loss = generate_paper.soft_dice_loss(prediction, target)
    torch.testing.assert_close(loss, torch.tensor(0.375))
    (gradient,) = torch.autograd.grad(loss, prediction)
    torch.testing.assert_close(
        gradient, torch.tensor([[-0.34375, 0.15625], [0.15625, 0.15625]])
    )
