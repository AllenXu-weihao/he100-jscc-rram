# He-100 板卡真实运行环境与 Python 版本说明

> 实测日期：2026-09-10（板卡系统时间仍显示 2026-09-09，慢一天）  
> SSH：`root@192.168.2.66`  
> JSCC 工程：`/root/He-100_Demo/Simple_MVM/JSCC_binary_inference`

## 一、必须先记住的结论

板卡同时装有 Python 3.6 和 Python 3.8，但本项目实际使用的是：

```text
/usr/bin/python -> /usr/local/python38/bin/python3.8
Python 3.8.15
```

板卡的另一个命令才是旧解释器：

```text
/usr/bin/python3 -> /usr/bin/python3.6
Python 3.6.5
```

因此运行 He-100 SDK 和 JSCC 实验时，必须继续使用：

```bash
/usr/bin/python 程序名.py 参数...
```

不要擅自改成 `python3`。`python3` 会进入 Python 3.6.5，可能不支持当前代码的语法和依赖。

## 二、操作系统和处理器

```text
主机名：pynq
系统：PYNQ Linux 2.4，基于 Ubuntu 18.04 Bionic
内核：Linux 4.14.0-xilinx-v2018.3
架构：ARM64 / aarch64，小端
CPU：4核 ARM Cortex-A53
最高频率：约1.2 GHz
内存：约3.9 GiB
Swap：无
根分区：59 GiB，采集时已用约8 GiB
GCC：Ubuntu/Linaro GCC 7.3.0
PYNQ Python包：2.4
```

设备树明确包含 `xlnx,zynqmp` 和 `arm,cortex-a53`，属于 Xilinx Zynq UltraScale+ MPSoC 软件栈。当前系统没有可直接读取的标准 `/proc/device-tree/model` 文本节点，所以不要仅凭软件环境臆造具体开发板商品型号。

## 三、Python解释器关系

```text
command -v python   -> /usr/bin/python
command -v python3  -> /usr/bin/python3
/usr/bin/python     -> /usr/local/python38/bin/python3.8
/usr/bin/python3    -> python3.6
```

Python 3.8.15 的构建信息：

```text
Python 3.8.15
GCC 7.3.0
site-packages: /usr/local/python38/lib/python3.8/site-packages
pip 22.2.2
```

项目运行命令使用 `/usr/bin/python` 是有意为之，不是书写习惯。

## 四、板上Python 3.8关键依赖

```text
numpy            1.23.4
Pillow           9.2.0
scipy            1.9.2
scikit-learn     1.1.2
pandas           1.5.0
matplotlib       3.6.1
opencv-python    4.6.0.66
torch            1.12.1
torchvision      0.13.1
onnxruntime      1.12.1
pynq             2.4
rpc-api          0.1（editable安装）
```

工程目录里的 `environment.json` 内容是 Windows 11、Python 3.12.4、NumPy 1.26.4、Pillow 10.3.0。它描述的是电脑侧开发/复现环境，不是板卡实际环境。`requirements.txt` 中的 NumPy 1.26.4 和 Pillow 10.3.0 同样不能覆盖板卡的实测版本。

## 五、He-100 SDK和驱动

SDK目录：

```text
/root/He-100_Demo/He100_sdk
```

核心文件：

```text
sdk_array_newsystem.py
base_api.py
global_func.py
libBaseApi.so
adc_cal_config.json
```

运行时实测：

```text
SDKArray初始化成功
libBaseApi version: 19
```

`libBaseApi.so` 是 ARM aarch64 的64位ELF动态库，只依赖板卡ARM运行环境，不能直接复制到Windows/x86 Python中运行。板卡字符设备存在：

```text
/dev/elememreram
```

这表明 SDK 通过本机内核驱动与忆阻器/FPGA硬件通信。还存在 `/dev/uio0`，符合PYNQ/FPGA用户态I/O环境。

从深层JSCC目录直接执行一段孤立的 `import He100_sdk` 可能因为模块搜索路径缺少 `/root/He-100_Demo` 而失败；正式项目代码通过硬件契约模块处理路径。若做独立SDK测试，应先：

```bash
cd /root/He-100_Demo
/usr/bin/python -c "from He100_sdk.sdk_array_newsystem import SDKArray; print('OK')"
```

## 六、VS Code Remote-SSH环境

板卡上运行的是远端 VS Code Server，而不是完整桌面版VS Code：

```text
VS Code Server：1.95.1
Commit：65edc4939843c90c34d61f4ce11704f09d3e5cb6
平台：arm64
路径：/root/.vscode-server/
```

关键远端扩展：

```text
ms-python.python-2026.4.0
ms-python.debugpy-2026.6.0
ms-python.vscode-pylance-2025.4.1
中文语言包 1.95
```

VS Code Server版本、Python扩展版本和Python解释器版本彼此独立。扩展较新并不表示板卡Python也变成了新版。

在 VS Code 中应把远程工作区解释器明确选成：

```text
/usr/bin/python
```

不要选择 `/usr/bin/python3`。

## 七、JSCC硬件工程实际配置

```text
工程根目录：/root/He-100_Demo/Simple_MVM/JSCC_binary_inference
主运行入口：jscc_hot_program_inference.py
硬件契约：he100_hardware_contract.py
MVM实现：jscc_crossbar_mvm.py
参数文件：parameters_npz/mnist_awgn_ratio_1_4_snr_19dB.npz
输入图像：input_digit5.png
```

项目使用两片忆阻器芯片：Encoder为chip 1，Decoder为chip 0；SDK可寻址阵列规模为每片576×128，当前JSCC映射使用48×105区域。三值权重通过相邻正负差分列表示，逻辑状态使用物理-8/+7，差分跨度15。

## 八、时间状态

采集时板卡显示：

```text
Local time: 2026-09-09 CST
RTC time: 1970-01-01
System clock synchronized: no
systemd-timesyncd active: yes
```

本地实际日期已经是2026-09-10。板卡没有有效RTC，自动时间戳不能天然作为可信实验时间；实验归档应同时记录电脑时间，或每次开机联网后显式同步板卡时间。

## 九、给其他Codex项目的硬性规则

1. 上板运行一律写全 `/usr/bin/python`。
2. 不要使用 `/usr/bin/python3`，它是Python 3.6.5。
3. 不要依据工程 `environment.json` 推断板卡依赖；它是Windows侧说明。
4. 不要在Windows或x86环境加载ARM版 `libBaseApi.so`。
5. 修改SDK源码前先区分Python 3.6遗留文件与当前Python 3.8运行文件。
6. 硬件实验必须在板卡上运行，电脑侧只做代码编辑、归档、NumPy分析和可视化。
7. 所有实验同时保存准确命令、解释器路径、权重批次、板卡时间与电脑时间。

