# -*- coding: utf-8 -*-
"""纯 NumPy 整数激活–三值权重 FPGA JSCC 单图推理入口。"""

from __future__ import annotations  # 保持类型注解兼容性。

import argparse  # 解析命令行实验参数。
import json  # 保存可复核的指标、诊断和阵列映射。
import math  # 用标量对数公式计算 PSNR。
from pathlib import Path  # 管理默认及用户指定路径。
from typing import Tuple  # 描述局部统计函数的两个返回数组。

import numpy as np  # 数据读取、指标和图像变换均显式使用 NumPy。
from PIL import Image  # 仅用于写出灰度 PNG，不参与推理数值计算。

from array_mapping import build_array_mapping  # 在报告中附上每层的输入行和读取列。
from fpga_jscc_integer import FPGAJSCCIntegerInference  # 导入整数三值矩阵推理引擎。


HERE = Path(__file__).resolve().parent  # 精简代码包目录。
DEFAULT_IMAGE = HERE / "input_digit5.png"  # 随包提供的28×28数字5输入。
DEFAULT_PARAMETER = HERE / "parameters_npz" / "mnist_awgn_ratio_1_4_snr_19dB.npz"


def read_input_image(path: Path) -> np.ndarray:
    """读取28×28灰度PNG并返回[1,28,28]、范围[0,1]的NumPy图像。"""
    pixels = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if pixels.shape != (28, 28):
        raise ValueError(f"输入图像必须是28×28，实际为{pixels.shape}")
    return pixels[np.newaxis].astype(np.float32) / 255.0


def _local_statistics(image: np.ndarray, window: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """用显式双循环计算每个 7×7 窗口的一阶和二阶矩，不调用滤波库。"""
    height, width = image.shape
    mean = np.zeros((height - window + 1, width - window + 1), dtype=np.float64)
    second = np.zeros_like(mean)
    for y in range(mean.shape[0]):
        for x in range(mean.shape[1]):
            patch = image[y:y + window, x:x + window].astype(np.float64)
            mean[y, x] = np.sum(patch) / (window * window)
            second[y, x] = np.sum(patch * patch) / (window * window)
    return mean, second


def image_metrics(reference: np.ndarray, reconstruction: np.ndarray) -> dict:
    """用显式公式计算单图 MSE、PSNR 和 7×7 均匀窗口 SSIM。"""
    ref = reference.squeeze().astype(np.float64)
    rec = reconstruction.squeeze().astype(np.float64)
    mse = float(np.sum((ref - rec) ** 2) / ref.size)
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    mean_x, second_x = _local_statistics(ref)
    mean_y, second_y = _local_statistics(rec)
    cross_mean = np.zeros_like(mean_x)  # 为逐窗口的 E[XY] 建立输出数组。
    for y in range(cross_mean.shape[0]):
        for x in range(cross_mean.shape[1]):
            cross_mean[y, x] = np.sum(ref[y:y + 7, x:x + 7] * rec[y:y + 7, x:x + 7]) / 49.0
    correction = 49.0 / 48.0
    var_x = correction * (second_x - mean_x * mean_x)
    var_y = correction * (second_y - mean_y * mean_y)
    covariance = correction * (cross_mean - mean_x * mean_y)
    numerator = (2 * mean_x * mean_y + 0.01**2) * (2 * covariance + 0.03**2)
    denominator = (mean_x * mean_x + mean_y * mean_y + 0.01**2) * (var_x + var_y + 0.03**2)
    return {"psnr_db": psnr, "ssim": float(np.sum(numerator / denominator) / numerator.size), "mse": mse}


def save_grayscale(array: np.ndarray, path: Path) -> None:
    """将 NumPy 灰度数组保存为 8-bit PNG。"""
    pixels = np.round(np.clip(array.squeeze(), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(pixels, mode="L").save(path)


def portable_path(path: Path) -> str:
    """包内文件写成相对路径，使报告复制到其他机器后保持一致。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(HERE).as_posix()
    except ValueError:
        return str(resolved)


def main() -> None:
    """运行一次保留6位小数的整数三值推理并输出审计报告。"""
    parser = argparse.ArgumentParser(description="Manual integer-input ternary-matrix FPGA Deep-JSCC inference")
    parser.add_argument("--parameter", type=Path, default=DEFAULT_PARAMETER)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--channel", choices=("AWGN", "Rayleigh"), default="AWGN")
    parser.add_argument("--snr", type=float, default=19.0)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image = read_input_image(args.image)
    parameter_file = args.parameter
    engine = FPGAJSCCIntegerInference(parameter_file, args.channel, args.snr)
    reconstruction = engine.infer(image, seed=args.seed)
    _, _, access_plan = build_array_mapping(engine.layers)
    metrics = image_metrics(image, reconstruction)
    run_log = {
        "implementation": "64-bit signed bit-plane binary differential-array functional simulation",
        "matrix_function": "ternary_integer_matmul (active rows + differential read columns; parallel channels per tile)",
        "integer_interface": "x_int=round(x*1e6); two's-complement bit-planes -> positive/negative binary-column counts -> tile integer; y=integer/1e6*alpha+bias",
        "parameter_file": portable_path(parameter_file),
        "model_training_condition": "MNIST, AWGN, bandwidth ratio 1/4, SNR 19 dB",
        "input_image": portable_path(args.image),
        "channel": args.channel,
        "snr_db": args.snr,
        "seed": args.seed,
        "metrics": metrics,
        "diagnostics": engine.diagnostics.as_dict(),
        "mapping": engine.mapping_summary(),
        "array_access_plan": access_plan,
    }
    save_grayscale(image, args.output / "input.png")
    save_grayscale(reconstruction, args.output / "reconstruction.png")
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output / "run_log.json").write_text(
        json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 终端只显示论文最关心的最终指标；完整配置与诊断信息保存在 run_log.json。
    print(f"PSNR (dB): {metrics['psnr_db']:.6f}")
    print(f"SSIM: {metrics['ssim']:.6f}")
    print(f"MSE: {metrics['mse']:.9f}")


if __name__ == "__main__":
    main()
