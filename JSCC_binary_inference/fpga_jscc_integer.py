# -*- coding: utf-8 -*-
"""整数激活 × 三值权重的纯 NumPy Deep-JSCC 推理。"""

from __future__ import annotations  # 允许前向引用类型。

from dataclasses import dataclass, field  # 集中保存整数格式、层参数和诊断结果。
import json  # 读取每层tile对应的物理行和差分列计划。
import math  # 计算信道噪声和功率归一化。
from pathlib import Path  # 读取随包提供的 NumPy 参数文件。
from typing import Dict, Tuple  # 为二维卷积参数提供类型说明。

import numpy as np  # 所有推理均为显式 NumPy 整数/浮点公式。


SIGNED_BITS = 64  # x_int为int64，因此使用64-bit二补码进行无损bit-plane分解。

@dataclass(frozen=True)
class IntegerConfig:
    """整数输入与小数恢复的固定缩放配置。"""

    decimal_places: int = 6  # 保留连续激活小数点后 6 位。
    ternary_threshold: float = 0.05  # 全精度影子权重的三值化阈值。

    @property
    def scale(self) -> int:
        return 16 # 连续值与整数码之间的比例为 1,000,000。


@dataclass
class Diagnostics:
    """记录十进制整数化舍入误差和各网络层调用情况。"""

    integer_values: int = 0  # 转换过的连续激活总数。
    max_rounding_error: float = 0.0  # 十进制整数化造成的最大绝对舍入误差。
    layer_calls: Dict[str, int] = field(default_factory=dict)  # 六个网络层的调用次数。

    def as_dict(self) -> dict:
        """转换为可直接保存到 JSON 的字典。"""
        return {
            "integer_values": self.integer_values,
            "decimal_places": 6,
            "integer_scale": 16,
            "signed_bit_width": SIGNED_BITS,
            "signed_encoding": "two's complement",
            "uses_48x105_binary_differential_arrays": True,
            "mapped_array_state_values": [0, 1],
            "max_rounding_error": self.max_rounding_error,
            "layer_calls": dict(self.layer_calls),
        }


@dataclass(frozen=True)
class DeployedLayer:
    """整数三值矩阵运算以及浮点后处理所需的单层参数。"""

    name: str  # 层名。
    kind: str  # conv 或 tconv。
    ternary_weight: np.ndarray  # 仅含 {-1,0,+1} 的整数权重。
    alpha: np.ndarray  # 每个输出通道的三值缩放系数。
    bias: np.ndarray  # 卷积偏置。
    stride: Tuple[int, int]  # 卷积步长。
    padding: Tuple[int, int]  # 卷积填充。
    output_padding: Tuple[int, int]  # 转置卷积额外输出尺寸。
    bn_weight: np.ndarray | None = None  # BatchNorm gamma。
    bn_bias: np.ndarray | None = None  # BatchNorm beta。
    bn_mean: np.ndarray | None = None  # BatchNorm 运行均值。
    bn_var: np.ndarray | None = None  # BatchNorm 运行方差。


def ternary_integer_matmul(
    x_integer: np.ndarray,
    binary_array: np.ndarray,
    active_rows: Tuple[int, int],
    read_columns: Tuple[int, int],
) -> np.ndarray:
    """用一个48×105二值差分阵列tile模拟有符号整数输入和多输出通道并行读出。

    `active_rows`和`read_columns`均为0-based闭区间。函数把int64输入展开为
    64-bit二补码bit-plane；每个bit-plane一次计算全部正/负列计数，恢复出
    全部输出通道的整数部分和，最后按二补码位权合成为该tile的int64输出。
    """
    x = np.asarray(x_integer)
    array = np.asarray(binary_array)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.integer):
        raise TypeError("x_integer必须是一维整数向量")
    if array.shape != (48, 105):
        raise ValueError(f"二值阵列必须是48×105，实际为{array.shape}")

    row_start, row_stop = map(int, active_rows)
    column_start, column_stop = map(int, read_columns)
    if not (0 <= row_start <= row_stop < 48):
        raise ValueError(f"激活行越界：{active_rows}")
    if not (0 <= column_start <= column_stop < 105):
        raise ValueError(f"读取列越界：{read_columns}")
    if (column_stop - column_start + 1) % 2 != 0:
        raise ValueError("读取列数必须为偶数，才能组成正/负差分列对")
    if x.size != row_stop - row_start + 1:
        raise ValueError(f"输入长度{x.size}与激活行数{row_stop - row_start + 1}不一致")

    block = array[row_start:row_stop + 1, column_start:column_stop + 1]
    if not np.isin(block, (0, 1)).all():
        raise ValueError("所选激活行和读取列必须只包含0或1")
    output_channels = block.shape[1] // 2

    # 数值为0的行在所有bit-plane均不产生贡献，提前移除以减少仿真计算量。
    x_signed = x.astype(np.int64, copy=False)
    nonzero_rows = np.flatnonzero(x_signed)
    if nonzero_rows.size == 0:
        return np.zeros(output_channels, dtype=np.int64)
    x_nonzero = np.ascontiguousarray(x_signed[nonzero_rows])
    block_nonzero = block[nonzero_rows].astype(np.int64, copy=False)

    # int64的内存位型就是64-bit二补码；按LSB→MSB提取全部bit-plane。
    unsigned = x_nonzero.view(np.uint64)
    shifts = np.arange(SIGNED_BITS, dtype=np.uint64)
    bit_planes = ((unsigned[:, None] >> shifts[None, :]) & np.uint64(1)).T.astype(np.int64)

    # [64,R,1]×[1,R,2*Cout]，对行求和后直接得到每个bit的正/负列整数计数。
    column_counts = np.sum(
        bit_planes[:, :, None] * block_nonzero[None, :, :], axis=1,
        dtype=np.int64,
    )
    count_plus = column_counts[:, 0::2]
    count_minus = column_counts[:, 1::2]
    bit_integer_outputs = (count_plus - count_minus).astype(np.int64)

    # b0...b62的位权为+2^b，b63是二补码符号位，位权为-2^63。
    output = np.zeros(output_channels, dtype=np.int64)
    int64_min, int64_max = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    for channel in range(output_channels):
        restored = 0
        for bit in range(SIGNED_BITS - 1):
            restored += int(bit_integer_outputs[bit, channel]) << bit
        restored -= int(bit_integer_outputs[SIGNED_BITS - 1, channel]) << (SIGNED_BITS - 1)
        if restored < int64_min or restored > int64_max:
            raise OverflowError(f"tile输出通道{channel}超出int64范围：{restored}")
        output[channel] = restored
    return output


def _pair(value: int | Tuple[int, int]) -> Tuple[int, int]:
    """把标量卷积参数统一为二维元组。"""
    return value if isinstance(value, tuple) else (int(value), int(value))


def _load_parameters(path: str | Path) -> dict[str, np.ndarray]:
    """从自包含 NPZ 读取网络参数，正式推理不依赖 PyTorch。"""
    with np.load(Path(path), allow_pickle=False) as archive:
        return {key: archive[key].astype(np.float32, copy=True) for key in archive.files}


def _ternarize(weight: np.ndarray, kind: str, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """计算整数三值权重和逐输出通道 alpha。"""
    clipped = np.clip(weight, -1.0, 1.0)  # 与训练前向一致，先限制影子权重范围。
    active = np.abs(clipped) > threshold  # 小权重被映射为零。
    ternary = np.where(active, np.sign(clipped), 0).astype(np.int8)  # 只保留 -1/0/+1。
    axes = (1, 2, 3) if kind == "conv" else (0, 2, 3)  # 按输出通道计算 alpha。
    numerator = np.sum(np.abs(clipped) * active, axis=axes)
    denominator = np.maximum(np.sum(active, axis=axes), 1)
    alpha = (numerator / denominator).astype(np.float32)
    return ternary, alpha


def _make_layer(
    state: dict[str, np.ndarray],
    name: str,
    kind: str,
    weight_key: str,
    bias_key: str,
    stride: int,
    padding: int,
    output_padding: int,
    bn_prefix: str | None,
    cfg: IntegerConfig,
) -> DeployedLayer:
    """把一层训练参数整理为整数矩阵运算与浮点恢复参数。"""
    ternary, alpha = _ternarize(state[weight_key], kind, cfg.ternary_threshold)
    bn = {} if bn_prefix is None else {
        "bn_weight": state[f"{bn_prefix}.weight"],
        "bn_bias": state[f"{bn_prefix}.bias"],
        "bn_mean": state[f"{bn_prefix}.running_mean"],
        "bn_var": state[f"{bn_prefix}.running_var"],
    }
    return DeployedLayer(
        name=name,
        kind=kind,
        ternary_weight=ternary,
        alpha=alpha,
        bias=state[bias_key],
        stride=_pair(stride),
        padding=_pair(padding),
        output_padding=_pair(output_padding),
        **bn,
    )


def load_deployed_layers(parameter_file: str | Path, cfg: IntegerConfig) -> Dict[str, DeployedLayer]:
    """建立与原 model.py 完全一致的三层编码器和三层解码器。"""
    state = _load_parameters(parameter_file)
    specs = (
        ("enc_conv1", "conv", "encoder.conv1.conv.weight", "encoder.conv1.conv.bias", 2, 2, 0, "encoder.conv1.bn"),
        ("enc_conv2", "conv", "encoder.conv2.conv.weight", "encoder.conv2.conv.bias", 1, 1, 0, "encoder.conv2.bn"),
        ("enc_conv5", "conv", "encoder.conv5.weight", "encoder.conv5.bias", 1, 1, 0, None),
        ("dec_tconv1", "tconv", "decoder.tconv1.transconv.weight", "decoder.tconv1.transconv.bias", 1, 1, 0, "decoder.tconv1.bn"),
        ("dec_tconv2", "tconv", "decoder.tconv2.transconv.weight", "decoder.tconv2.transconv.bias", 1, 1, 0, "decoder.tconv2.bn"),
        ("dec_tconv5", "tconv", "decoder.tconv5.weight", "decoder.tconv5.bias", 2, 2, 1, None),
    )
    return {spec[0]: _make_layer(state, *spec, cfg=cfg) for spec in specs}


class FPGAJSCCIntegerInference:
    """直接接收整数激活并执行真实三值矩阵运算的推理引擎。"""

    def __init__(self, parameter_file: str | Path, channel: str = "AWGN", snr_db: float = 19.0):
        self.cfg = IntegerConfig()
        self.layers = load_deployed_layers(parameter_file, self.cfg)
        mapping_dir = Path(parameter_file).resolve().parent.parent / "array_mapping"
        self.encoder_binary_array = np.load(mapping_dir / "encoder_binary_array_48x105.npy")
        self.decoder_binary_array = np.load(mapping_dir / "decoder_binary_array_48x105.npy")
        self.access_plan = json.loads((mapping_dir / "row_column_access_plan.json").read_text(encoding="utf-8"))
        self.tiles_by_layer: Dict[str, list[dict]] = {}
        for group in ("encoder", "decoder"):
            for tile in self.access_plan[group]:
                self.tiles_by_layer.setdefault(tile["layer"], []).append(tile)
        self.channel = channel.upper()
        self.snr_db = float(snr_db)
        self.diagnostics = Diagnostics()
        if self.channel not in {"AWGN", "RAYLEIGH"}:
            raise ValueError("channel 只能是 AWGN 或 Rayleigh")

    def decimal_to_integer(self, values: np.ndarray) -> np.ndarray:
        """把连续激活乘 10^6 并取整，得到保留 6 位小数的 int64 输入。"""
        decimal = np.asarray(values, dtype=np.float32)
        integer = np.rint(decimal.astype(np.float64) * self.cfg.scale).astype(np.int64)
        self.diagnostics.integer_values += decimal.size
        recovered = integer.astype(np.float64) / self.cfg.scale
        self.diagnostics.max_rounding_error = max(
            self.diagnostics.max_rounding_error,
            float(np.max(np.abs(decimal.astype(np.float64) - recovered))),
        )
        return integer

    def integer_to_decimal(self, integer_mac: np.ndarray) -> np.ndarray:
        """将真实整数矩阵输出除以 10^6，恢复为小数域的未缩放 MAC。"""
        return (integer_mac.astype(np.float64) / float(self.cfg.scale)).astype(np.float32)

    def _crossbar_tiles_integer(self, logical_input: np.ndarray, layer: DeployedLayer) -> np.ndarray:
        """逐tile施加输入；每个tile内部一次并行恢复全部输出通道，再累加部分和。"""
        output_channels = layer.ternary_weight.shape[0] if layer.kind == "conv" else layer.ternary_weight.shape[1]
        result = np.zeros(output_channels, dtype=np.int64)
        binary_array = self.encoder_binary_array if layer.name.startswith("enc_") else self.decoder_binary_array
        for tile in self.tiles_by_layer[layer.name]:
            logical_start, logical_stop = tile["logical_input_rows"]
            tile_input = logical_input[logical_start:logical_stop + 1]
            tile_output = ternary_integer_matmul(
                tile_input,
                binary_array,
                tuple(tile["physical_input_rows"]),
                tuple(tile["read_columns"]),
            )
            result += tile_output
        return result

    def _conv_integer(self, integer_input: np.ndarray, layer: DeployedLayer) -> np.ndarray:
        """逐滑窗调用二值差分tile的64-bit二补码并行列读出，返回精确整数MAC。"""
        cout, _, kh, kw = layer.ternary_weight.shape
        stride_h, stride_w = layer.stride
        pad_h, pad_w = layer.padding
        _, height, width = integer_input.shape
        padded = np.pad(integer_input, ((0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
        out_h = (height + 2 * pad_h - kh) // stride_h + 1
        out_w = (width + 2 * pad_w - kw) // stride_w + 1
        output = np.zeros((cout, out_h, out_w), dtype=np.int64)
        for out_y in range(out_h):
            for out_x in range(out_w):
                y0, x0 = out_y * stride_h, out_x * stride_w
                integer_patch = padded[:, y0:y0 + kh, x0:x0 + kw].reshape(-1).astype(np.int64)
                output[:, out_y, out_x] = self._crossbar_tiles_integer(integer_patch, layer)
        return output

    def _tconv_integer(self, integer_input: np.ndarray, layer: DeployedLayer) -> np.ndarray:
        """逐输入位置调用二值差分tile的多通道整数读出并散射累加。"""
        _, cout, kh, kw = layer.ternary_weight.shape
        stride_h, stride_w = layer.stride
        pad_h, pad_w = layer.padding
        out_pad_h, out_pad_w = layer.output_padding
        _, height, width = integer_input.shape
        internal_h = (height - 1) * stride_h + kh + out_pad_h
        internal_w = (width - 1) * stride_w + kw + out_pad_w
        output = np.zeros((cout, internal_h, internal_w), dtype=np.int64)
        logical_rows = integer_input.shape[0] * kh * kw
        rows_per_channel = kh * kw
        for in_y in range(height):
            for in_x in range(width):
                for kernel_y in range(kh):
                    for kernel_x in range(kw):
                        x_vector = np.zeros(logical_rows, dtype=np.int64)
                        kernel_offset = kernel_y * kw + kernel_x
                        for channel in range(integer_input.shape[0]):
                            x_vector[channel * rows_per_channel + kernel_offset] = integer_input[channel, in_y, in_x]
                        contribution = self._crossbar_tiles_integer(x_vector, layer)
                        output[:, in_y * stride_h + kernel_y, in_x * stride_w + kernel_x] += contribution
        if pad_h or pad_w:
            output = output[:, pad_h:internal_h - pad_h, pad_w:internal_w - pad_w]
        return output

    def _recover_layer_output(self, integer_mac: np.ndarray, layer: DeployedLayer) -> np.ndarray:
        """整数 MAC → 除 10^6 → alpha → bias → 可选 BN。"""
        unscaled_decimal = self.integer_to_decimal(integer_mac)
        output = unscaled_decimal * layer.alpha[:, None, None] + layer.bias[:, None, None]
        if layer.bn_weight is not None:
            normalized = (output - layer.bn_mean[:, None, None]) / np.sqrt(layer.bn_var[:, None, None] + 1e-5)
            output = normalized * layer.bn_weight[:, None, None] + layer.bn_bias[:, None, None]
        return output.astype(np.float32)

    def run_layer(self, decimal_input: np.ndarray, name: str) -> np.ndarray:
        """连续输入量化为整数，执行三值整数矩阵，再恢复成下一层使用的小数。"""
        layer = self.layers[name]
        self.diagnostics.layer_calls[name] = self.diagnostics.layer_calls.get(name, 0) + 1
        integer_input = self.decimal_to_integer(decimal_input)
        integer_mac = self._conv_integer(integer_input, layer) if layer.kind == "conv" else self._tconv_integer(integer_input, layer)
        return self._recover_layer_output(integer_mac, layer)

    def _channel(self, latent: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """在小数域显式计算 AWGN 或带理想均衡的 Rayleigh 信道。"""
        power = max(float(np.mean(latent.astype(np.float64) ** 2)), 1e-12)
        noise_power = power / (10.0 ** (self.snr_db / 10.0))
        if self.channel == "AWGN":
            return latent + rng.standard_normal(latent.shape).astype(np.float32) * math.sqrt(noise_power / 2.0)
        half = latent.shape[0] // 2
        real, imag = latent[:half], latent[half:]
        h_real = float(rng.standard_normal() * math.sqrt(0.5))
        h_imag = float(rng.standard_normal() * math.sqrt(0.5))
        noise_real = rng.standard_normal(real.shape).astype(np.float32) * math.sqrt(noise_power / 2.0)
        noise_imag = rng.standard_normal(imag.shape).astype(np.float32) * math.sqrt(noise_power / 2.0)
        received_real = h_real * real - h_imag * imag + noise_real
        received_imag = h_real * imag + h_imag * real + noise_imag
        magnitude_square = h_real * h_real + h_imag * h_imag + 1e-8
        return np.concatenate(((received_real * h_real + received_imag * h_imag) / magnitude_square,
                               (received_imag * h_real - received_real * h_imag) / magnitude_square), axis=0)

    def infer(self, image: np.ndarray, seed: int = 20260719) -> np.ndarray:
        """执行 Encoder → channel → Decoder 的完整整数三值 JSCC 推理。"""
        x = np.asarray(image, dtype=np.float32)
        if x.shape != (1, 28, 28):
            raise ValueError("输入必须是 [1,28,28] 的单张 MNIST 灰度图")
        self.diagnostics = Diagnostics()
        rng = np.random.default_rng(seed)
        x = self.run_layer(x, "enc_conv1")
        x = self.run_layer(x, "enc_conv2")
        latent = self.run_layer(x, "enc_conv5")
        latent = latent / math.sqrt(float(np.mean(latent.astype(np.float64) ** 2)) + 1e-8)
        x = self._channel(latent.astype(np.float32), rng)
        x = self.run_layer(x, "dec_tconv1")
        x = self.run_layer(x, "dec_tconv2")
        x = self.run_layer(x, "dec_tconv5")
        return np.clip(x, 0.0, 1.0).astype(np.float32)

    def mapping_summary(self) -> list[dict]:
        """报告每层整数矩阵形状和三值后缩放关系。"""
        result = []
        for layer in self.layers.values():
            if layer.kind == "conv":
                cout, cin, kh, kw = layer.ternary_weight.shape
            else:
                cin, cout, kh, kw = layer.ternary_weight.shape
            result.append({
                "layer": layer.name,
                "operator": layer.kind,
                "integer_matrix_shape": [int(cin * kh * kw), int(cout)],
                "weight_values": [-1, 0, 1],
                "post_scaling": "integer_mac / 1e6 * alpha + bias (+ optional BN)",
            })
        return result
