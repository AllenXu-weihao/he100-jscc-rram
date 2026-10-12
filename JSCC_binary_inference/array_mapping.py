# -*- coding: utf-8 -*-
"""生成 Encoder/Decoder 各自 48×105 的二值差分阵列和行列访问计划。"""

from __future__ import annotations  # 允许直接引用后续类型。

import math  # 计算每层需要的 48 行分块数量。
from typing import Dict, Tuple  # 描述层字典和映射返回值。

import numpy as np  # 保存二值阵列和三值权重展开矩阵。

from fpga_jscc_integer import DeployedLayer  # 读取已部署层的三值权重和类型信息。


ARRAY_ROWS = 48  # Encoder和Decoder各自使用48行。
ARRAY_COLS = 105  # Encoder和Decoder各自使用105列。


def _weight_matrix(layer: DeployedLayer) -> np.ndarray:
    """将Conv/TConv三值核展开为[逻辑输入行,输出通道]。"""
    if layer.kind == "conv":
        cout, cin, kh, kw = layer.ternary_weight.shape
        return layer.ternary_weight.transpose(1, 2, 3, 0).reshape(cin * kh * kw, cout)
    cin, cout, kh, kw = layer.ternary_weight.shape
    return layer.ternary_weight.transpose(0, 2, 3, 1).reshape(cin * kh * kw, cout)


def _split_ranges(row_count: int) -> Tuple[Tuple[int, int], ...]:
    """按原48行阵列策略均匀分割逻辑输入行。"""
    tile_count = int(math.ceil(row_count / ARRAY_ROWS))
    rows_per_tile = int(math.ceil(row_count / tile_count))
    return tuple((start, min(start + rows_per_tile, row_count)) for start in range(0, row_count, rows_per_tile))


def _differential_binary_state(ternary_matrix: np.ndarray) -> np.ndarray:
    """把-1/0/+1编码为相邻正/负列中的0/1状态。"""
    rows, outputs = ternary_matrix.shape
    binary_state = np.zeros((rows, 2 * outputs), dtype=np.uint8)
    binary_state[:, 0::2] = (ternary_matrix == 1).astype(np.uint8)
    binary_state[:, 1::2] = (ternary_matrix == -1).astype(np.uint8)
    return binary_state


def build_array_mapping(layers: Dict[str, DeployedLayer]) -> Tuple[np.ndarray, np.ndarray, dict]:
    """构建两个48×105矩阵，并给出六层每个tile的行列读取计划。"""
    encoder = np.full((ARRAY_ROWS, ARRAY_COLS), np.nan, dtype=np.float32)
    decoder = np.full((ARRAY_ROWS, ARRAY_COLS), np.nan, dtype=np.float32)
    plan = {
        "index_base": 0,
        "note": "Mapped cells contain only 0/1; unused cells remain NaN; coordinates are 0-based inclusive ranges.",
        "mapped_state_values": [0, 1],
        "unused_cell_value": "NaN",
        "encoder": [],
        "decoder": [],
    }
    groups = (
        ("encoder", encoder, ("enc_conv1", "enc_conv2", "enc_conv5")),
        ("decoder", decoder, ("dec_tconv1", "dec_tconv2", "dec_tconv5")),
    )
    for group_name, physical_array, layer_names in groups:
        next_column = 0
        for layer_name in layer_names:
            layer = layers[layer_name]
            matrix = _weight_matrix(layer)
            output_count = matrix.shape[1]
            columns_per_tile = 2 * output_count
            for tile_index, (row_start, row_stop) in enumerate(_split_ranges(matrix.shape[0])):
                tile_matrix = matrix[row_start:row_stop]
                tile_binary_state = _differential_binary_state(tile_matrix)
                column_start = next_column
                column_stop = column_start + columns_per_tile
                if column_stop > ARRAY_COLS:
                    raise ValueError(f"{group_name}映射超过105列：{layer_name} tile {tile_index}")
                physical_array[:tile_matrix.shape[0], column_start:column_stop] = tile_binary_state
                plan[group_name].append({
                    "layer": layer_name,
                    "tile": tile_index,
                    "logical_input_rows": [row_start, row_stop - 1],
                    "physical_input_rows": [0, tile_matrix.shape[0] - 1],
                    "read_columns": [column_start, column_stop - 1],
                    "column_pairs": [
                        {"output_channel": channel, "positive_column": column_start + 2 * channel,
                         "negative_column": column_start + 2 * channel + 1}
                        for channel in range(output_count)
                    ],
                })
                next_column = column_stop
        plan[group_name + "_used_columns"] = [0, next_column - 1]
    return encoder, decoder, plan
