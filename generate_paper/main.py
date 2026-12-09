#!/usr/bin/env python3
# Copyright (c) 2024 Paschalis Bizopoulos
"""Compare deep learning models for lung and COVID-19 lesion segmentation in CT."""

from __future__ import annotations

import itertools
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast, override
from zipfile import ZipFile

import gdown
import nibabel as nib
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from fvcore.nn import FlopCountAnalysis
from matplotlib import gridspec
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.stats import gaussian_kde
from skimage.measure import marching_cubes
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as tf

from segmentation_models_pytorch import FPN, Linknet, PSPNet, Unet, metrics

if TYPE_CHECKING:
    from collections.abc import Callable

    type _PILAffine = Callable[
        [Image.Image, float, list[int], float, list[float]], Image.Image
    ]
    type _MarchingCubesResult = tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.int32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
    ]
RUNTIME_DIR = Path(
    os.environ.get(
        "FLAKE_ARTIFACT_DIR",
        Path.home()
        / (
            "github.com/pbizopoulos/comprehensive-comparison-of-deep-lear"
            "ning-models-for-lung-and-covid-19-lesion-segmentation-in-ct/"
            "generate_paper/tmp"
        ),
    )
)
_RESOURCE_PATH = Path(__file__).resolve().parent


class _SegmentationSlices(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    images: npt.NDArray[np.float64]
    mask_lesions: npt.NDArray[np.float64]
    mask_lungs: npt.NDArray[np.float64]

    def __init__(self, *, use_transforms: bool, smoke: bool) -> None:
        self.rng = np.random.default_rng(seed=0)
        self.use_transforms = use_transforms
        self.image_size = 64 if smoke else 512

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = self.images[..., index]
        mask_lesion = self.mask_lesions[..., index]
        mask_lung = self.mask_lungs[..., index]
        image -= image.min()
        image /= image.max()
        image_pil = tf.to_pil_image(image.astype("float32"))
        mask_lesion_pil = tf.to_pil_image(mask_lesion.astype("uint8"))
        mask_lung_pil = tf.to_pil_image(mask_lung.astype("uint8"))
        resize = cast("Callable[[Image.Image, list[int]], Image.Image]", tf.resize)
        image_pil = resize(image_pil, [self.image_size, self.image_size])
        mask_lesion_pil = resize(mask_lesion_pil, [self.image_size, self.image_size])
        mask_lung_pil = resize(mask_lung_pil, [self.image_size, self.image_size])
        if self.use_transforms:
            flip_threshold = 0.5
            if self.rng.random() > flip_threshold:
                image_pil = image_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask_lesion_pil = mask_lesion_pil.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )
                mask_lung_pil = mask_lung_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.rng.random() > flip_threshold:
                image_pil = image_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask_lesion_pil = mask_lesion_pil.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )
                mask_lung_pil = mask_lung_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            scale = self.rng.random() + 0.5
            rotation = 360 * self.rng.random() - 180
            affine = cast(
                "_PILAffine",
                tf.affine,
            )
            image_pil = affine(image_pil, rotation, [0, 0], scale, [0.0, 0.0])
            mask_lesion_pil = affine(
                mask_lesion_pil, rotation, [0, 0], scale, [0.0, 0.0]
            )
            mask_lung_pil = affine(mask_lung_pil, rotation, [0, 0], scale, [0.0, 0.0])
        return (
            tf.to_tensor(image_pil),
            tf.to_tensor(mask_lung_pil).bool(),
            tf.to_tensor(mask_lesion_pil).bool(),
        )

    def __len__(self) -> int:
        return int(self.images.shape[-1])


class _TrainingSlices(_SegmentationSlices):
    def __init__(
        self,
        index_range: range,
        *,
        use_transforms: bool,
        smoke: bool,
    ) -> None:
        super().__init__(use_transforms=use_transforms, smoke=smoke)
        if smoke:
            self.images = self.rng.standard_normal((512, 512, 1))
            self.mask_lesions = self.rng.standard_normal((512, 512, 1))
            self.mask_lungs = self.rng.standard_normal((512, 512, 1))
        else:
            urls = [
                "https://drive.google.com/uc?id=1SJoMelgRqb0EuqlTuq6dxBWf2j9Kno8S",
                "https://drive.google.com/uc?id=1MEqpbpwXjrLrH42DqDygWeSkDq0bi92f",
                "https://drive.google.com/uc?id=1zj4N_KV0LBko1VSQ7FPZ38eaEGNU0K6-",
            ]
            file_names = [
                "tr_im.nii.gz",
                "tr_mask.nii.gz",
                "tr_lungmasks_updated.nii.gz",
            ]
            for url, file_name in zip(urls, file_names, strict=True):
                nifti_file_path = RUNTIME_DIR / file_name
                if not nifti_file_path.is_file():
                    gdown.download(url, nifti_file_path.as_posix(), quiet=False)
            images = cast("nib.Nifti1Image", nib.load(RUNTIME_DIR / "tr_im.nii.gz"))
            self.images = cast("npt.NDArray[np.float64]", images.get_fdata())[
                ...,
                index_range,
            ]
            mask_lesions = cast(
                "nib.Nifti1Image",
                nib.load(RUNTIME_DIR / "tr_mask.nii.gz"),
            )
            self.mask_lesions = cast(
                "npt.NDArray[np.float64]",
                mask_lesions.get_fdata(),
            )[..., index_range]
            mask_lungs = cast(
                "nib.Nifti1Image",
                nib.load(RUNTIME_DIR / "tr_lungmasks_updated.nii.gz"),
            )
            self.mask_lungs = cast("npt.NDArray[np.float64]", mask_lungs.get_fdata())[
                ...,
                index_range,
            ]


class _TestVolumeSlices(_SegmentationSlices):
    def __init__(
        self,
        index_volume: int,
        *,
        use_transforms: bool,
        smoke: bool,
    ) -> None:
        super().__init__(use_transforms=use_transforms, smoke=smoke)
        if smoke:
            self.images = self.rng.standard_normal((64, 64, 13))
            self.mask_lesions = self.rng.standard_normal((64, 64, 13))
            self.mask_lungs = self.rng.standard_normal((64, 64, 13))
        else:
            urls = [
                "https://drive.google.com/uc?id=1ruTiKdmqhqdbE9xOEmjQGing76nrTK2m",
                "https://drive.google.com/uc?id=1gVuDwFeAGa6jIVX9MeJV5ByIHFpOo5Bp",
                "https://drive.google.com/uc?id=1MIp89YhuAKh4as2v_5DUoExgt6-y3AnH",
            ]
            file_names = ["rp_im.zip", "rp_msk.zip", "rp_lung_msk.zip"]
            for url, file_name in zip(urls, file_names, strict=True):
                zip_file_name_path = RUNTIME_DIR / file_name
                if not zip_file_name_path.is_file():
                    gdown.download(url, zip_file_name_path.as_posix(), quiet=False)
                    with ZipFile(zip_file_name_path, "r") as zip_file:
                        zip_file.extractall(RUNTIME_DIR)
            image_file_paths = sorted((RUNTIME_DIR / "rp_im/").glob("*.nii.gz"))
            images = cast("nib.Nifti1Image", nib.load(image_file_paths[index_volume]))
            self.images = cast("npt.NDArray[np.float64]", images.get_fdata())
            mask_lesions_file_paths = sorted(
                (RUNTIME_DIR / "rp_msk/").glob("*.nii.gz"),
            )
            mask_lesions = cast(
                "nib.Nifti1Image",
                nib.load(mask_lesions_file_paths[index_volume]),
            )
            self.mask_lesions = cast(
                "npt.NDArray[np.float64]",
                mask_lesions.get_fdata(),
            )
            mask_lungs_file_paths = sorted(
                (RUNTIME_DIR / "rp_lung_msk/").glob("*.nii.gz"),
            )
            mask_lungs = cast(
                "nib.Nifti1Image",
                nib.load(mask_lungs_file_paths[index_volume]),
            )
            self.mask_lungs = cast("npt.NDArray[np.float64]", mask_lungs.get_fdata())


def soft_dice_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute the batch-wide Dice loss with unit smoothing on probabilities."""
    intersection = (target * prediction).sum()
    false_positive = prediction.sum() - intersection
    false_negative = target.sum() - intersection
    twice_intersection = 2 * intersection
    return 1 - (twice_intersection + 1) / (
        twice_intersection + false_negative + false_positive + 1
    )


def _calculate_metrics(
    mask: torch.Tensor,
    prediction: torch.Tensor,
) -> tuple[float, float, float]:
    tp, fp, fn, tn = metrics.get_stats(
        cast("torch.FloatTensor", prediction),
        cast("torch.LongTensor", mask),
        mode="binary",
        threshold=0.5,
    )
    f1_score = metrics.f1_score(tp, fp, fn, tn, reduction="micro")
    sensitivity = metrics.sensitivity(tp, fp, fn, tn)
    specificity = metrics.specificity(tp, fp, fn, tn)
    return (sensitivity.item(), specificity.item(), f1_score.item())


def _save_figure_3d(
    architecture: str,
    encoder_weights: str | None,
    experiment_name: str,
    step_size: int,
    volume: npt.NDArray[np.float64],
) -> None:
    isosurface_level = 0.5
    binary_volume = volume > isosurface_level
    binary_volume[0, 0, 0:10] = 0
    binary_volume[0, 0, 10:20] = 1
    verts, faces, *_ = cast(
        "Callable[..., _MarchingCubesResult]",
        marching_cubes,
    )(binary_volume, isosurface_level, step_size=step_size)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(
        verts[:, 0],
        verts[:, 1],
        faces,
        verts[:, 2],
        alpha=0.5,
        rasterized=True,
    )
    ax.set_xlim([1, volume.shape[0]])
    ax.set_ylim([1, volume.shape[1]])
    ax.set_zlim([1, volume.shape[2]])
    ax.xaxis.set_ticklabels([])
    ax.yaxis.set_ticklabels([])
    ax.zaxis.set_ticklabels([])
    for line in ax.xaxis.get_ticklines():
        line.set_visible(False)
    for line in ax.yaxis.get_ticklines():
        line.set_visible(False)
    for line in ax.zaxis.get_ticklines():
        line.set_visible(False)
    plt.savefig(
        RUNTIME_DIR / f"{experiment_name}-{architecture}-{encoder_weights}-volume.png",
    )
    plt.close()


def _save_figure_architecture_box(
    architecture_names: list[str],
    dice: npt.NDArray[np.float64],
    experiment_name: str,
) -> None:
    dice_ = dice.reshape(dice.shape[0], -1).T
    plt.subplots()
    plt.boxplot(dice_)
    plt.grid(visible=True)
    plt.xticks(
        ticks=np.arange(len(architecture_names)) + 1,
        labels=architecture_names,
        fontsize=15,
    )
    plt.ylim((70, 100))
    plt.savefig(RUNTIME_DIR / f"{experiment_name}-boxplot-dice.png")
    plt.close()


def _save_figure_histogram(
    experiment_name: str,
    hist_images: npt.NDArray[np.float64],
    hist_masks: npt.NDArray[np.float64],
    hist_range: tuple[float, float],
) -> None:
    t_linspace_array = np.linspace(hist_range[0], hist_range[1], hist_masks.shape[-1])
    hist_images = hist_images.reshape(-1, hist_images.shape[-1]).sum(0)
    hist_masks = hist_masks.reshape(-1, hist_masks.shape[-1]).sum(0)
    hist_maxes = max([hist_images.max(), hist_masks.max()])
    hist_images /= hist_maxes
    hist_masks /= hist_maxes
    _, ax = plt.subplots()
    plt.bar(
        t_linspace_array,
        hist_images,
        width=t_linspace_array[1] - t_linspace_array[0],
        align="center",
        label="Images",
    )
    plt.bar(
        t_linspace_array,
        hist_masks,
        width=t_linspace_array[1] - t_linspace_array[0],
        align="center",
        label="Masks",
    )
    plt.xlabel("Normalized values", fontsize=15)
    plt.xlim(hist_range)
    plt.ylim((10 ** (-7), 1))
    plt.grid(visible=True, which="both")
    ax.set_yscale("log")
    ax.legend()
    plt.savefig(RUNTIME_DIR / f"{experiment_name}-hist.png")
    plt.close()


def _save_figure_image(experiment_name: str, image: torch.Tensor) -> None:
    image_array = image.cpu().numpy()
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.imshow(image_array, cmap="gray", vmin=-0.5, vmax=0.5)
    plt.savefig(RUNTIME_DIR / f"{experiment_name}-image.png")
    plt.close()


def _save_figure_image_masked(
    figure_prefix: str,
    *,
    image: torch.Tensor,
    mask: torch.Tensor,
    prediction: torch.Tensor,
) -> None:
    image_array = image.cpu().numpy()
    mask_array = mask.cpu().numpy()
    prediction_array = prediction.cpu().detach().numpy()
    prediction_threshold = 0.5
    prediction_array = prediction_array > prediction_threshold
    correct = mask_array * prediction_array
    false = np.logical_xor(mask_array, prediction_array)
    _, ax = plt.subplots()
    ax.tick_params(labelbottom=False, labelleft=False)
    plt.imshow(image_array, cmap="gray", vmin=-0.5, vmax=0.5)
    plt.imshow(correct, cmap="Greens", alpha=0.3)
    plt.imshow(false, cmap="Reds", alpha=0.3)
    plt.savefig(RUNTIME_DIR / f"{figure_prefix}-masked-image.png")
    plt.close()


def _save_figure_initialization_box(
    dice: npt.NDArray[np.float64],
    encoders_weights: list[str | None],
) -> None:
    dice_ = dice.reshape(-1, dice.shape[-1])
    plt.subplots()
    plt.boxplot(dice_)
    plt.grid(visible=True)
    plt.xticks(
        ticks=np.arange(len(encoders_weights)) + 1,
        labels=[str(encoder_weights) for encoder_weights in encoders_weights],
        fontsize=15,
    )
    plt.ylim((70, 100))
    plt.savefig(RUNTIME_DIR / "initialization-boxplot-dice.png")
    plt.close()


def _save_figure_loss(
    architecture_names: list[str],
    experiment_name: str,
    loss: npt.NDArray[np.float64],
    train_or_validation: str,
    ylim: list[float],
) -> None:
    loss = np.nan_to_num(loss)
    p1 = []
    p2 = []
    t_range_array = np.arange(1, loss.shape[-1] + 1)
    loss = loss.reshape(loss.shape[0], -1, loss.shape[-1])
    loss_mean_list = loss.mean(1)
    loss_std_list = loss.std(1)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][: len(loss_mean_list)]
    _, ax = plt.subplots()
    for _index, (loss_mean, loss_std, color) in enumerate(
        zip(loss_mean_list, loss_std_list, colors, strict=True),
    ):
        ax.fill_between(
            t_range_array,
            loss_mean + loss_std,
            loss_mean - loss_std,
            facecolor=color,
            alpha=0.3,
        )
        p1.append(ax.plot(t_range_array, loss_mean, color=color))
        p2.append(ax.fill(np.nan, np.nan, color, alpha=0.3))
    ax.legend(
        [(p2[index][0], p1[index][0]) for index in range(len(p1))],
        architecture_names,
        loc="upper right",
    )
    plt.grid(visible=True)
    plt.autoscale(enable=True, axis="x", tight=True)
    plt.ylim(ylim[0], ylim[1])
    if train_or_validation not in ["Train", "Validation"]:
        plt.xlabel("Epochs", fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize="large")
    ax.tick_params(axis="both", which="minor", labelsize="large")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.savefig(
        RUNTIME_DIR
        / f"{experiment_name}-{train_or_validation.lower().replace(' ', '-')}-loss.png",
    )
    plt.close()


def _save_figure_scatter(
    architecture_names: list[str],
    dice: npt.NDArray[np.float64],
    experiment_name: str,
    num_parameters_array: npt.NDArray[np.float64],
    ylim: list[int],
) -> None:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][
        : len(num_parameters_array)
    ]
    dice_ = dice.mean(-1)
    _, ax = plt.subplots()
    for num_parameters, dice_element, architecture_name, color in zip(
        num_parameters_array,
        dice_,
        architecture_names,
        colors,
        strict=True,
    ):
        plt.scatter(num_parameters, dice_element, c=color, label=architecture_name, s=3)
    xmin = 0
    xmax = 80
    ymin = ylim[0]
    ymax = ylim[1]
    nbins = 100
    x_mgrid, y_mgrid = np.meshgrid(
        np.linspace(xmin, xmax, nbins),
        np.linspace(ymin, ymax, nbins),
        indexing="ij",
    )
    positions = np.vstack([x_mgrid.ravel(), y_mgrid.ravel()])
    values = np.vstack([num_parameters_array.flatten(), dice_.flatten()])
    if values.shape[1] > values.shape[0]:
        kernel = gaussian_kde(values)
        z_grid = np.reshape(kernel(positions).T, x_mgrid.shape)
        ax.imshow(
            np.rot90(z_grid),
            cmap="Greens",
            extent=(xmin, xmax, ymin, ymax),
            alpha=0.5,
        )
    plt.grid(visible=True)
    plt.xlabel("Number of parameters ($10^6$)", fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize="large")
    ax.tick_params(axis="both", which="minor", labelsize="large")
    plt.xlim((xmin, xmax))
    plt.ylim(ylim[0], ylim[1])
    ax.legend(loc="lower right")
    ax.set_aspect(aspect="auto")
    plt.savefig(
        RUNTIME_DIR / f"{experiment_name}-scatter-dice-vs-num-parameters.png",
    )
    plt.close()


def _save_figure_weights(
    architecture_name: str,
    encoder_weights: str,
    experiment_name: str,
    model: nn.Module,
) -> None:
    rows = 8
    columns = 8
    plt.figure(figsize=(4, 4.6))
    gs = gridspec.GridSpec(rows, columns, wspace=0.0, hspace=0.0, left=0)
    for rows_index in range(rows):
        for columns_index in range(columns):
            weight = cast("nn.Conv2d", next(model.children()).conv1).weight[
                rows_index * rows + columns_index
            ]
            ax = plt.subplot(gs[rows_index, columns_index])
            plt.imshow(
                weight[0].detach().cpu().numpy(),
                cmap="gray",
                vmin=-0.4,
                vmax=0.4,
            )
            ax.set_xticklabels([])
            ax.set_yticklabels([])
    plt.savefig(
        RUNTIME_DIR
        / f"{experiment_name}-{architecture_name}-{encoder_weights}-weights.png",
    )
    plt.close()


def _compile_manuscript() -> None:
    """Copy and compile the manuscript after generating its artifacts."""
    for filename in ("ms.tex", "ms.bib"):
        shutil.copy2(_RESOURCE_PATH / filename, RUNTIME_DIR / filename)
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        message = "latexmk is required to compile the manuscript"
        raise RuntimeError(message)
    subprocess.run(  # noqa: S603
        [latexmk, "-pdf", "ms.tex"],
        cwd=RUNTIME_DIR,
        check=True,
    )


def main(*, smoke: bool = False) -> None:  # noqa: C901,PLR0912,PLR0915
    """Train lung and COVID models and generate corresponding images and tables."""
    RUNTIME_DIR.mkdir(exist_ok=True, parents=True)
    plt.rcParams["image.interpolation"] = "none"
    plt.rcParams["savefig.bbox"] = "tight"
    if smoke:
        torch.set_num_threads(1)
        encoder_names = ["resnet18"]
        num_epochs = 1
        range_test_volume = range(1)
        range_train = range(1)
        range_validation = range(2, 4)
        step_size = 10
        architectures = [Unet, Linknet, FPN, PSPNet]
    else:
        encoder_names = [
            "vgg11",
            "vgg13",
            "vgg19",
            "resnet18",
            "resnet34",
            "resnet50",
            "resnet101",
            "resnet152",
            "densenet121",
            "densenet161",
            "densenet169",
            "densenet201",
            "resnext50_32x4d",
            "dpn68",
            "dpn98",
            "mobilenet_v2",
            "xception",
            "inceptionv4",
            "efficientnet-b0",
            "efficientnet-b1",
            "efficientnet-b2",
            "efficientnet-b3",
            "efficientnet-b4",
            "efficientnet-b5",
            "efficientnet-b6",
        ]
        num_epochs = 100
        range_test_volume = range(9)
        range_train = range(80)
        range_validation = range(80, 100)
        step_size = 1
        architectures = [Unet, Linknet, FPN, PSPNet]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 2
    architecture_names = [architecture.__name__ for architecture in architectures]
    experiments = [
        "Lung segmentation",
        "Lesion segmentation A",
        "Lesion segmentation B",
    ]
    experiment_names = [
        experiment.lower().replace(" ", "-") for experiment in experiments
    ]
    encoders_weights = [None, "imagenet"]
    dataset_train = _TrainingSlices(range_train, use_transforms=True, smoke=smoke)
    dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
    dataset_validation = _TrainingSlices(
        range_validation, use_transforms=False, smoke=smoke
    )
    dataloader_validation = DataLoader(dataset_validation, batch_size=batch_size)
    metric_names = ["Sens", "Spec", "Dice"]
    metrics_array: npt.NDArray[np.float64] = np.zeros(
        (
            len(experiments),
            len(architectures),
            len(encoder_names),
            len(encoders_weights),
            len(metric_names),
        ),
    )
    num_parameters_array = np.zeros((len(architectures), len(encoder_names)))
    hist_bins = 100
    hist_range = (-0.5, 0.5)
    hist_images_array = np.zeros((len(experiments), hist_bins))
    hist_masks_array = np.zeros_like(hist_images_array)
    loss_train_array = np.zeros(
        (
            len(experiments),
            len(architectures),
            len(encoder_names),
            len(encoders_weights),
            num_epochs,
        ),
    )
    loss_validation_array = np.zeros_like(loss_train_array)
    flops_array = np.zeros(
        (
            len(experiments),
            len(architectures),
            len(encoder_names),
            len(encoders_weights),
        ),
    )
    num_slices_test = 0
    for experiment_name_index, experiment_name in enumerate(experiment_names):
        for architecture_index, (architecture, architecture_name) in enumerate(
            zip(architectures, architecture_names, strict=True),
        ):
            for encoder_name_index, encoder_name in enumerate(encoder_names):
                for encoder_weights_index, encoder_weights in enumerate(
                    encoders_weights,
                ):
                    if smoke and encoder_weights == "imagenet":
                        model = architecture(
                            encoder_name,
                            encoder_weights=None,
                            activation="sigmoid",
                            in_channels=1,
                        ).to(device)
                    else:
                        model = architecture(
                            encoder_name,
                            encoder_weights=encoder_weights,
                            activation="sigmoid",
                            in_channels=1,
                        ).to(device)
                    num_parameters_array[architecture_index, encoder_name_index] = sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                    optimizer = optim.Adam(model.parameters())
                    loss_validation_best = float("inf")
                    model_file_path = RUNTIME_DIR / (
                        "{experiment_name}-{architecture_name}-"
                        "{encoder_name}-{encoder_weights}.pt"
                    )
                    flops = FlopCountAnalysis(
                        model,
                        dataloader_train.dataset[0][0].unsqueeze(0).to(device),
                    )
                    flops_array[
                        experiment_name_index,
                        architecture_index,
                        encoder_name_index,
                        encoder_weights_index,
                    ] = flops.total()
                    for epoch_index in range(num_epochs):
                        loss_train_sum = 0.0
                        model.train()
                        for batch_images, mask_lungs, mask_lesions in dataloader_train:
                            if experiment_name == experiment_names[0]:
                                masks = mask_lungs
                            elif experiment_name == experiment_names[1]:
                                masks = mask_lesions
                            else:
                                batch_images.mul_(mask_lungs)
                                masks = mask_lesions
                            images = batch_images.to(device)
                            masks = masks.to(device)
                            predictions = model(images)
                            if (
                                architecture_name == architecture_names[0]
                                and encoder_name == encoder_names[0]
                                and (encoder_weights == encoders_weights[0])
                                and (epoch_index == num_epochs - 1)
                            ):
                                _save_figure_image(experiment_name, images[0, 0])
                                _save_figure_image_masked(
                                    f"{experiment_name}-mask-train",
                                    image=images[0, 0],
                                    mask=masks[0, 0],
                                    prediction=masks[0, 0],
                                )
                                _save_figure_image_masked(
                                    f"{experiment_name}-prediction-train",
                                    image=images[0, 0],
                                    mask=masks[0, 0],
                                    prediction=predictions[0, 0],
                                )
                            if (
                                architecture_name == architecture_names[0]
                                and encoder_name == "resnet18"
                            ):
                                if epoch_index == 0:
                                    _save_figure_weights(
                                        architecture_name,
                                        f"{encoder_weights}-before",
                                        experiment_name,
                                        model,
                                    )
                                if epoch_index == num_epochs - 1:
                                    _save_figure_weights(
                                        architecture_name,
                                        f"{encoder_weights}-after",
                                        experiment_name,
                                        model,
                                    )
                            loss = soft_dice_loss(predictions, masks)
                            loss_train_sum += loss.item()
                            optimizer.zero_grad()
                            torch.autograd.backward(loss)
                            optimizer.step()
                        loss_train = loss_train_sum / len(dataloader_train)
                        loss_train_array[
                            experiment_name_index,
                            architecture_index,
                            encoder_name_index,
                            encoder_weights_index,
                            epoch_index,
                        ] = loss_train
                        loss_validation_sum = 0.0
                        model.eval()
                        with torch.no_grad():
                            for (
                                batch_images,
                                mask_lungs,
                                mask_lesions,
                            ) in dataloader_validation:
                                if experiment_name == experiment_names[0]:
                                    masks = mask_lungs
                                elif experiment_name == experiment_names[1]:
                                    masks = mask_lesions
                                else:
                                    batch_images.mul_(mask_lungs)
                                    masks = mask_lesions
                                images = batch_images.to(device)
                                masks = masks.to(device)
                                predictions = model(images)
                                loss = soft_dice_loss(predictions, masks)
                                loss_validation_sum += loss.item()
                            loss_validation = loss_validation_sum / len(
                                dataloader_validation,
                            )
                            loss_validation_array[
                                experiment_name_index,
                                architecture_index,
                                encoder_name_index,
                                encoder_weights_index,
                                epoch_index,
                            ] = loss_validation
                            if loss_validation < loss_validation_best:
                                loss_validation_best = loss_validation
                                torch.save(model.state_dict(), model_file_path)
                    if smoke and encoder_weights == "imagenet":
                        model = architecture(
                            encoder_name,
                            encoder_weights=None,
                            activation="sigmoid",
                            in_channels=1,
                        ).to(device)
                    else:
                        model = architecture(
                            encoder_name,
                            encoder_weights=encoder_weights,
                            activation="sigmoid",
                            in_channels=1,
                        ).to(device)
                    model.load_state_dict(
                        torch.load(model_file_path, weights_only=True),
                    )
                    num_slices_test = 0
                    for index_test_volume in range_test_volume:
                        dataset_test = _TestVolumeSlices(
                            index_test_volume,
                            use_transforms=False,
                            smoke=smoke,
                        )
                        dataloader_test = DataLoader(dataset_test)
                        num_slices_test += len(dataloader_test)
                        model.eval()
                        with torch.no_grad():
                            for (
                                batch_images,
                                mask_lungs,
                                mask_lesions,
                            ) in dataloader_test:
                                if experiment_name == experiment_names[0]:
                                    masks = mask_lungs
                                elif experiment_name == experiment_names[1]:
                                    masks = mask_lesions
                                else:
                                    batch_images.mul_(mask_lungs)
                                    masks = mask_lesions
                                images = batch_images.to(device)
                                masks = masks.to(device)
                                predictions = model(images)
                                if (
                                    architecture_name == architecture_names[0]
                                    and encoder_name == encoder_names[0]
                                    and (encoder_weights == encoders_weights[0])
                                ):
                                    hist_images_array[experiment_name_index] += (
                                        np.histogram(
                                            images.cpu(),
                                            hist_bins,
                                            hist_range,
                                        )[0]
                                    )
                                    hist_masks_array[experiment_name_index] += (
                                        np.histogram(
                                            images.cpu() * masks.cpu(),
                                            hist_bins,
                                            hist_range,
                                        )[0]
                                    )
                                metrics_values = _calculate_metrics(masks, predictions)
                                metrics_array[
                                    experiment_name_index,
                                    architecture_index,
                                    encoder_name_index,
                                    encoder_weights_index,
                                ] += metrics_values
                            if index_test_volume == 0:
                                index_test = 12
                                images = dataset_test[index_test][0]
                                mask_lungs = dataset_test[index_test][1]
                                mask_lesions = dataset_test[index_test][2]
                                if experiment_name == experiment_names[0]:
                                    masks = mask_lungs
                                elif experiment_name == experiment_names[1]:
                                    masks = mask_lesions
                                else:
                                    images *= mask_lungs
                                    masks = mask_lesions
                                predictions = model(images.unsqueeze(0).to(device))
                                encoder_label = encoder_name.replace("_", "")
                                _save_figure_image_masked(
                                    f"{experiment_name}-{architecture_name}-{encoder_label}",
                                    image=images[0],
                                    mask=masks[0],
                                    prediction=predictions[0, 0],
                                )
                            if (
                                index_test_volume == 0
                                and encoder_name == "resnet18"
                                and (encoder_weights is None)
                            ):
                                image_shape = dataset_test[0][0].shape[-2:]
                                volume_mask_array = np.zeros(
                                    (*image_shape, len(dataset_test)),
                                )
                                volume_prediction_array = np.zeros(
                                    (*image_shape, len(dataset_test)),
                                )
                                for slice_volume_index in range(len(dataset_test)):
                                    images, mask_lungs, mask_lesions = dataset_test[
                                        slice_volume_index
                                    ]
                                    if experiment_name == experiment_names[0]:
                                        masks = mask_lungs
                                    elif experiment_name == experiment_names[1]:
                                        masks = mask_lesions
                                    else:
                                        images *= mask_lungs
                                        masks = mask_lesions
                                    volume_mask_array[:, :, slice_volume_index] = masks[
                                        0
                                    ].float()
                                    predictions = model(images.unsqueeze(0).to(device))
                                    volume_prediction_array[
                                        :,
                                        :,
                                        slice_volume_index,
                                    ] = predictions[0].float().cpu()
                                volume_mask_array = volume_mask_array[:, :, ::-1]
                                if architecture_name == "Unet":
                                    _save_figure_3d(
                                        "mask",
                                        "",
                                        experiment_name,
                                        step_size,
                                        volume_mask_array,
                                    )
                                volume_prediction_array = volume_prediction_array[
                                    :,
                                    :,
                                    ::-1,
                                ]
                                _save_figure_3d(
                                    architecture_name,
                                    encoder_weights,
                                    experiment_name,
                                    step_size,
                                    volume_prediction_array,
                                )
                    if smoke:
                        model_file_path.unlink()
    for hist_images, hist_masks, experiment_name in zip(
        hist_images_array,
        hist_masks_array,
        experiment_names,
        strict=True,
    ):
        _save_figure_histogram(experiment_name, hist_images, hist_masks, hist_range)
    for experiment_name, loss_train_, loss_validation_ in zip(
        experiment_names,
        loss_train_array,
        loss_validation_array,
        strict=True,
    ):
        _save_figure_loss(
            architecture_names,
            experiment_name,
            loss_train_,
            "Train",
            [0, 1],
        )
        _save_figure_loss(
            architecture_names,
            experiment_name,
            loss_validation_,
            "Validation",
            [0, 1],
        )
    _save_figure_loss(
        architecture_names,
        experiment_names[2],
        loss_train_array[2] - loss_train_array[1],
        "Train diff",
        [-0.4, 0.4],
    )
    _save_figure_loss(
        architecture_names,
        experiment_names[2],
        loss_validation_array[2] - loss_validation_array[1],
        "Validation diff",
        [-0.4, 0.4],
    )
    if num_slices_test == 0:
        msg = "No test slices were evaluated"
        raise ValueError(msg)
    metrics_array = 100 * np.nan_to_num(metrics_array) / num_slices_test
    num_parameters_array = num_parameters_array / 10**6
    for index, experiment_name in enumerate(experiment_names):
        metrics_ = metrics_array[index, ...]
        _save_figure_architecture_box(
            architecture_names,
            metrics_[..., -1],
            experiment_name,
        )
        _save_figure_scatter(
            architecture_names,
            metrics_[..., -1],
            experiment_name,
            num_parameters_array,
            [70, 100],
        )
    _save_figure_scatter(
        architecture_names,
        metrics_array[2, ..., -1] - metrics_array[1, ..., -1],
        "diff",
        num_parameters_array,
        [-15, 15],
    )
    _save_figure_initialization_box(metrics_array[..., -1], encoders_weights)
    encoder_weights_mean = (
        metrics_array[..., -1].reshape(-1, len(encoders_weights)).mean(0).round(1)
    )
    encoder_mean = (
        metrics_array.transpose([2, 0, 1, 3, 4])
        .reshape(metrics_array.shape[2], -1)
        .mean(1)
    )
    metrics_array = metrics_array.transpose([1, 2, 3, 0, 4])
    metrics_array_global_mean = metrics_array.reshape(
        -1,
        math.prod(metrics_array.shape[2:]),
    ).mean(0)
    metrics_array = np.concatenate(
        (metrics_array, metrics_array.mean(1, keepdims=True)),
        1,
    )
    metrics_array = metrics_array.reshape(-1, math.prod(metrics_array.shape[2:]))
    num_parameters_array_global_mean = num_parameters_array.mean()
    num_parameters_array = np.concatenate(
        (num_parameters_array, num_parameters_array.mean(1, keepdims=True)),
        1,
    )
    flops_array /= 10**9
    flops_array = flops_array.mean(0).mean(-1)
    flops_array_global_mean = flops_array.mean()
    flops_array = np.concatenate((flops_array, flops_array.mean(1, keepdims=True)), 1)
    index = pd.MultiIndex.from_product(
        [
            architecture_names,
            [encoder_name.replace("_", "") for encoder_name in encoder_names]
            + ["Mean"],
        ],
    )
    multicolumn = pd.MultiIndex.from_product(
        [
            [str(encoder_weights) for encoder_weights in encoders_weights],
            experiments,
            metric_names,
        ],
    )
    metrics_df = pd.DataFrame(metrics_array, index=index, columns=multicolumn)
    metrics_df["Performance", "related", "Pars (M)"] = num_parameters_array.flatten()
    metrics_df["Performance", "related", "FLOPS (B)"] = flops_array.flatten()
    metrics_df.loc[("Global", "Mean"), :] = np.append(
        metrics_array_global_mean,
        (num_parameters_array_global_mean, flops_array_global_mean),
    )
    metrics_df.index.names = ["Architecture", "Encoder"]
    metrics_df = metrics_df.round(1)
    maxs_per_column = metrics_df.max(axis=0)
    maxs_per_column_index = metrics_df.idxmax(axis=0).to_numpy()
    styler = metrics_df.style
    styler.format(precision=1)
    styler.highlight_max(props="bfseries: ;")
    styler.highlight_min(props="bfseries: ;")
    styler.to_latex(RUNTIME_DIR / "metrics.tex", hrules=True, multicol_align="c")
    keys = (
        ["epochs-num", "batch-size", "test-slices-num", "encoder-best", "encoder-worst"]
        + [
            f"{experiment_name}-{encoder_weights}-mean"
            for experiment_name, encoder_weights in itertools.product(
                experiment_names,
                encoders_weights,
            )
        ]
        + [
            f"{experiment_name}-{encoder_weights}-max"
            for experiment_name, encoder_weights in itertools.product(
                experiment_names,
                encoders_weights,
            )
        ]
        + [
            f"{encoder_weights}-{stat}"
            for encoder_weights, stat in itertools.product(encoders_weights, ["mean"])
        ]
        + [
            f"{experiment_name}-architecture-{encoder_weights}-index-max"
            for experiment_name, encoder_weights in itertools.product(
                experiment_names,
                encoders_weights,
            )
        ]
        + [
            f"{experiment_name}-encoder-{encoder_weights}-index-max"
            for experiment_name, encoder_weights in itertools.product(
                experiment_names,
                encoders_weights,
            )
        ]
        + [
            f"{experiment}-{architecture}-{weights}-mean"
            for experiment, architecture, weights in itertools.product(
                experiment_names,
                architecture_names,
                encoders_weights,
            )
        ]
    )
    values = (
        [
            str(int(num_epochs)),
            str(int(batch_size)),
            str(int(num_slices_test)),
            encoder_names[encoder_mean.argmax()].replace("_", ""),
            encoder_names[encoder_mean.argmin()].replace("_", ""),
        ]
        + [
            metrics_df.loc[
                ("Global", "Mean"), (str(encoder_weights), experiment, "Dice")
            ]
            for experiment, encoder_weights in itertools.product(
                experiments,
                encoders_weights,
            )
        ]
        + [
            maxs_per_column.iloc[2],
            maxs_per_column.iloc[11],
            maxs_per_column.iloc[5],
            maxs_per_column.iloc[14],
            maxs_per_column.iloc[8],
            maxs_per_column.iloc[17],
            encoder_weights_mean[0],
            encoder_weights_mean[1],
            maxs_per_column_index[2][0],
            maxs_per_column_index[2][1],
            maxs_per_column_index[11][0],
            maxs_per_column_index[11][1],
            maxs_per_column_index[5][0],
            maxs_per_column_index[5][1],
            maxs_per_column_index[14][0],
            maxs_per_column_index[14][1],
            maxs_per_column_index[8][0],
            maxs_per_column_index[8][1],
            maxs_per_column_index[17][0],
            maxs_per_column_index[17][1],
        ]
        + [
            metrics_df.loc[
                (architecture_name, "Mean"), (str(encoder_weights), experiment, "Dice")
            ]
            for experiment, architecture_name, encoder_weights in itertools.product(
                experiments,
                architecture_names,
                encoders_weights,
            )
        ]
    )
    keys_values_df = pd.DataFrame({"key": keys, "value": values})
    keys_values_df.to_csv(RUNTIME_DIR / "keys-values.csv")
    _compile_manuscript()


if __name__ == "__main__":
    main()
