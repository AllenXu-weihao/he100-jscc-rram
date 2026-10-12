# FPGA JSCC Integer Ternary Binary-Array Inference

## 1. 项目简介

本工程提供一个自包含的 MNIST 三值 Deep-JSCC 单图推理实现。网络参数、输入图像、阵列映射、推理程序和复现脚本均包含在同一目录中。

卷积和转置卷积使用以下计算形式：

- 激活量乘以 `10^6` 并取整；
- 权重限制为 `-1、0、+1`；
- Encoder 和 Decoder 分别映射到一张 `48×105` 二值差分阵列；
- 已映射阵列单元只包含 `0` 或 `1`；
- 未使用阵列区域保存为 `NaN`；
- 每次 tile 调用同时读出该 tile 的全部输出通道；
- 不使用具体电导、读电压、电流或电导归一化公式。

当前实现是 NumPy 功能仿真，不依赖 PyTorch。其目的是提供清晰的 FPGA/阵列接口，使硬件实现者可以替换 `ternary_integer_matmul` 中的二值阵列乘法部分。

## 2. 文件结构

```text
FPGA_JSCC_integer_ternary_binary_array_clean/
├── README.md
├── requirements.txt
├── environment.json
├── reproduce.ps1
├── fpga_jscc_integer.py
├── array_mapping.py
├── export_array_mapping.py
├── export_encoder_latent_maps.py
├── run_inference.py
├── input_digit5.png
├── parameters_npz/
│   └── mnist_awgn_ratio_1_4_snr_19dB.npz
├── array_mapping/
│   ├── encoder_binary_array_48x105.npy
│   ├── encoder_binary_array_48x105.csv
│   ├── decoder_binary_array_48x105.npy
│   ├── decoder_binary_array_48x105.csv
│   └── row_column_access_plan.json
└── outputs/
    ├── input.png
    ├── reconstruction.png
    ├── metrics.json
    └── run_log.json
```

## 3. 文件作用

### `fpga_jscc_integer.py`

核心推理程序，包含：

- 三值权重生成和逐输出通道缩放因子 `alpha`；
- Encoder 三层卷积；
- AWGN 和 Rayleigh 信道；
- Decoder 三层转置卷积；
- 连续激活与整数激活之间的 `10^6` 缩放；
- 二补码 bit-plane 分解；
- `48×105` 二值差分阵列访问；
- 正负列相减、移位累加和浮点域后处理。

硬件替换接口为：

```python
ternary_integer_matmul(
    x_integer,
    binary_array,
    active_rows,
    read_columns,
)
```

参数含义：

- `x_integer`：当前 tile 的一维整数输入向量；
- `binary_array`：Encoder 或 Decoder 的完整 `48×105` 二值差分阵列；
- `active_rows`：本次激活的物理行，0-based 闭区间；
- `read_columns`：本次读取的正负差分列，0-based 闭区间；
- 返回值：该 tile 所有输出通道的整数部分和。

### `array_mapping.py`

将六层三值权重展开并映射到 Encoder 和 Decoder 阵列中，同时生成逐层 tile 的行列访问计划。

### `export_array_mapping.py`

重新生成两张二值阵列及其 CSV 文件，并导出 `row_column_access_plan.json`。

### `run_inference.py`

读取输入图像，执行完整 Encoder–channel–Decoder 推理，保存重构图像、PSNR、SSIM 和运行日志。

### `export_encoder_latent_maps.py`

导出 Encoder 最后一层产生的两个 `14×14` 潜在语义通道，用于论文绘图。

### `reproduce.ps1`

Windows PowerShell 一键复现入口：安装依赖、重新生成二值阵列，并运行 19 dB AWGN 单图推理。

## 4. 三值权重与二值差分阵列

每个输出通道使用相邻的正列和负列。映射关系为：

| 三值权重 | 正列 | 负列 |
|---:|---:|---:|
| `+1` | `1` | `0` |
| `0` | `0` | `0` |
| `-1` | `0` | `1` |

因此：

```text
positive_column - negative_column = ternary_weight
```

阵列中不会出现 `(1,1)` 权重对。未映射区域为 `NaN`，不参与任何推理访问。

## 5. 二值阵列计算

对于第 `b` 个输入 bit-plane，正列和负列分别计算：

```text
count_plus[b,j]  = Σ_i bit[i,b] × array[i, positive_column_j]
count_minus[b,j] = Σ_i bit[i,b] × array[i, negative_column_j]
```

该 bit 对输出通道 `j` 的整数贡献为：

```text
partial[b,j] = count_plus[b,j] - count_minus[b,j]
```

这里不计算电流，也不除以读电压或电导差。随后按照有符号二补码位权恢复完整整数 MAC：

```text
y_int[j] = Σ_(b=0)^62 partial[b,j] × 2^b
           - partial[63,j] × 2^63
```

## 6. 网络层后处理

阵列产生的整数结果先恢复为小数域：

```text
y_ternary = y_int / 10^6
```

再执行逐输出通道缩放、偏置和可选 BatchNorm：

```text
y = alpha × y_ternary + bias
y = BatchNorm(y)    # 仅适用于包含BN的层
```

`alpha` 仍然是三值网络所需的数字域缩放因子，与阵列的0/1状态无关。

## 7. 运行方法

在 PowerShell 中进入工程目录后执行：

```powershell
.\reproduce.ps1
```

也可以分步运行：

```powershell
python -m pip install -r requirements.txt
python export_array_mapping.py
python run_inference.py --channel AWGN --snr 19 --seed 20260719 --output outputs
```

## 8. 默认复现结果

使用随工程提供的数字5、19 dB AWGN 模型和随机种子 `20260719`：

```text
PSNR: 29.603582 dB
SSIM: 0.987550
MSE: 0.001095574
```

二值阵列版本与原理想差分电导版本的最终重构图像逐像素一致。

## 9. 仿真边界

本工程验证网络结构、整数接口、tile 地址、二值差分权重映射和端到端算法功能，不模拟：

- 具体器件电导；
- 读电压和列电流；
- ADC 或 DAC；
- 器件偏差、漂移和读噪声；
- 线阻、IR drop 和外围电路时序；
- 完整 FPGA 定点后处理。

如果由真实硬件替换 `ternary_integer_matmul`，硬件返回值应保持为同一 tile 全部输出通道的整数部分和，以便无缝衔接现有卷积、缩放和网络后处理逻辑。
