# -*- coding: utf-8 -*-
"""导出48×105二值差分阵列、CSV和逐层行列读取计划。"""

import json  # 保存可直接核查的行列访问计划。
from pathlib import Path  # 使用复现包内部的相对路径。

import numpy as np  # 保存矩阵为NPY和CSV。

from array_mapping import build_array_mapping  # 构建映射，不参与推理数值计算。
from fpga_jscc_integer import IntegerConfig, load_deployed_layers  # 直接读取并三值化唯一模型。


HERE = Path(__file__).resolve().parent
PARAMETER = HERE / "parameters_npz" / "mnist_awgn_ratio_1_4_snr_19dB.npz"
OUTPUT = HERE / "array_mapping"


def main() -> None:
    """生成两张完整矩阵和一份访问计划。"""
    layers = load_deployed_layers(PARAMETER, IntegerConfig())
    encoder, decoder, plan = build_array_mapping(layers)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "encoder_binary_array_48x105.npy", encoder)
    np.save(OUTPUT / "decoder_binary_array_48x105.npy", decoder)
    np.savetxt(OUTPUT / "encoder_binary_array_48x105.csv", encoder, delimiter=",", fmt="%.0f")
    np.savetxt(OUTPUT / "decoder_binary_array_48x105.csv", decoder, delimiter=",", fmt="%.0f")
    (OUTPUT / "row_column_access_plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Encoder used columns: {plan['encoder_used_columns']}")
    print(f"Decoder used columns: {plan['decoder_used_columns']}")
    print(f"映射已保存至：{OUTPUT}")


if __name__ == "__main__":
    main()
