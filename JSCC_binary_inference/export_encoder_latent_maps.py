from pathlib import Path
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from fpga_jscc_integer import FPGAJSCCIntegerInference
from run_inference import read_input_image


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs" / "encoder_latent_2x14x14"


def save_channel(channel: np.ndarray, path: Path, cmap, norm) -> None:
    fig = plt.figure(figsize=(1.4, 1.4), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(channel, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(path, dpi=600, bbox_inches=None, pad_inches=0, facecolor="white")
    plt.close(fig)


def main() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)

    image = read_input_image(HERE / "input_digit5.png")
    engine = FPGAJSCCIntegerInference(
        HERE / "parameters_npz" / "mnist_awgn_ratio_1_4_snr_19dB.npz",
        channel="AWGN",
        snr_db=19.0,
    )

    x = engine.run_layer(image, "enc_conv1")
    x = engine.run_layer(x, "enc_conv2")
    latent_raw = engine.run_layer(x, "enc_conv5").astype(np.float32)
    rms = math.sqrt(float(np.mean(latent_raw.astype(np.float64) ** 2)) + 1e-8)
    latent = (latent_raw / rms).astype(np.float32)

    np.save(OUTPUT / "encoder_latent_raw_2x14x14.npy", latent_raw)
    np.save(OUTPUT / "encoder_latent_normalized_2x14x14.npy", latent)
    for index in range(2):
        np.savetxt(
            OUTPUT / f"encoder_latent_channel_{index + 1}.csv",
            latent[index], delimiter=",", fmt="%.8f"
        )

    limit = float(np.max(np.abs(latent)))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list(
        "latent_diverging", ["#23658A", "#F7F7F4", "#E6863B"], N=256
    )
    grayscale_cmap = LinearSegmentedColormap.from_list(
        "latent_grayscale", ["#111111", "#B8B8B8", "#FFFFFF"], N=256
    )

    for index in range(2):
        save_channel(
            latent[index],
            OUTPUT / f"encoder_latent_channel_{index + 1}.png",
            cmap,
            norm,
        )
        save_channel(
            latent[index],
            OUTPUT / f"encoder_latent_channel_{index + 1}_grayscale.png",
            grayscale_cmap,
            norm,
        )

    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.72), dpi=300)
    for index, ax in enumerate(axes):
        image_artist = ax.imshow(
            latent[index], cmap=cmap, norm=norm, interpolation="nearest"
        )
        ax.set_title(f"Latent channel {index + 1}", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(image_artist, ax=axes, fraction=0.038, pad=0.035)
    colorbar.set_label("Normalized activation", labelpad=4)
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.04, top=0.88, wspace=0.08)
    fig.savefig(OUTPUT / "encoder_latent_channels_preview.png", dpi=600, facecolor="white")
    fig.savefig(OUTPUT / "encoder_latent_channels_preview.svg", facecolor="white")
    fig.savefig(OUTPUT / "encoder_latent_channels_preview.pdf", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.72), dpi=300)
    for index, ax in enumerate(axes):
        image_artist = ax.imshow(
            latent[index], cmap=grayscale_cmap, norm=norm, interpolation="nearest"
        )
        ax.set_title(f"Latent channel {index + 1}", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(image_artist, ax=axes, fraction=0.038, pad=0.035)
    colorbar.set_label("Normalized activation", labelpad=4)
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.04, top=0.88, wspace=0.08)
    fig.savefig(OUTPUT / "encoder_latent_channels_grayscale_preview.png", dpi=600, facecolor="white")
    fig.savefig(OUTPUT / "encoder_latent_channels_grayscale_preview.svg", facecolor="white")
    fig.savefig(OUTPUT / "encoder_latent_channels_grayscale_preview.pdf", facecolor="white")
    plt.close(fig)

    print(f"shape={latent.shape}")
    print(f"raw_rms={rms:.9f}")
    print(f"normalized_min={latent.min():.9f}")
    print(f"normalized_max={latent.max():.9f}")


if __name__ == "__main__":
    main()
