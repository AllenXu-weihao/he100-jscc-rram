# Cursor交接：He-100忆阻器JSCC底层原理可视化HTML

## 任务目标

请基于本文件与同目录代码，制作一个**单页离线中文HTML**，用于向非专业人员和研究生解释He-100板卡上JSCC图像传输的真实数据流。重点不是美化，而是把CPU/FPGA/忆阻器/ADC的边界、每层数据形状、int8/int9量化、差分权重、tile分块和误差传播讲透。

输出建议：`visualization/jscc_rram_dataflow_cn.html`。不得联网加载库，CSS和JavaScript全部内嵌。不要修改板上运行程序。

## 必须遵守的事实边界

1. 已验证事实必须标“代码已验证”或“API已说明”。
2. 厂商未公开FPGA RTL，因此不能声称掌握SDK内部每一级时序。
3. `expand_mode=1`由SDK/FPGA完成输入展开。厂商FashionMNIST参考代码展示的是把整数幅值展开为若干个`-1/0/+1`脉冲平面；因此不要画成未经证实的“普通二进制8根线同时输入”。
4. 当前最高水平代码的`SDK_OUTPUT_DIVISOR=1.0`：真实`calculate()`输出没有再次统一除以15。只有用读回的`-8/+7`离散权重做NumPy预测时，才把差分除以15恢复逻辑三值权重。最后一层再使用实测tile斜率/偏置校准。
5. 不要把BatchNorm描述为在线自动校准。推理时BN参数固定。
6. 板卡系统时钟曾慢一天，显示的2026-09-03归档可能实际发生于2026-09-04。

## 一、原始图像与网络输入

实际输入文件：`input_digit5.png`。

```text
PNG解码结果：28×28，uint8，784个像素，范围0…255
当前图像非零像素：174个左右；零值比例0.778061
CPU预处理：灰度图 → float32 → 除以255
网络输入：1×28×28，float32，范围0…1
```

这里不存在固定的“1位符号＋3位整数＋6位小数”格式。神经网络激活在CPU内是浮点数；每次准备调用忆阻器tile时，CPU才动态量化：

```text
maximum = max(abs(tile_x))
scale8 = maximum / 127
q8 = clip(round(tile_x / scale8), -128, 127)
tile_x ≈ scale8 × q8
```

`q8`是纯有符号整数，没有小数位；小数精度保存在CPU侧浮点尺度`scale8`中。不同层、不同tile可以有不同尺度。

## 二、训练参数到物理权重

模型参数文件中的卷积权重是float32。运行代码执行：

```text
原权重裁剪到[-1,1]
abs(weight)>0.05判为有效
有效权重取sign，得到{-1,0,+1}
每个输出通道保存alpha，恢复三值化前的平均幅值
```

逻辑三值权重由相邻物理列差分表示：

```text
+1：正列+7，负列-8
-1：正列-8，负列+7
 0：两列相同，差分为0
```

Encoder写入chip 1，Decoder写入chip 0。每片SDK可寻址阵列为576×128；当前JSCC只在每片的`48×105`打包区域中放六层权重。不同逻辑tile复用物理行0…47，但占用不同物理列。

## 三、六层真实形状

### Encoder

```text
enc_conv1
  输入特征：1×28×28
  权重：16×1×5×5
  im2col：196×25（196个滑窗，每个25数）
  MVM：25 → 16，1个tile
  输出：16×14×14
  后处理：alpha、bias、固定BatchNorm

enc_conv2
  权重：10×16×3×3
  im2col：196×144
  MVM：144 → 10，拆3个tile，每tile最多48个输入维度
  输出：10×14×14
  后处理：alpha、bias、固定BatchNorm

enc_conv5
  权重：2×10×3×3
  im2col：196×90
  MVM：90 → 2，拆2个tile
  输出：2×14×14，共392个信道潜变量
  后处理：alpha、bias；无BN；随后整个潜变量做RMS功率归一化
```

信道在CPU数字域仿真：归一化潜变量加入19 dB AWGN，随机种子20260901。

### Decoder

```text
dec_tconv1
  输入：2×14×14
  转置卷积展开：1764×18（1764=14×14×3×3）
  MVM：18 → 10，1个tile
  scatter/add后输出：10×14×14
  后处理：alpha、bias、固定BatchNorm

dec_tconv2
  权重：10×16×3×3
  转置卷积展开：1764×90
  MVM：90 → 16，2个tile
  scatter/add后输出：16×14×14
  后处理：alpha、bias、固定BatchNorm

dec_tconv5
  权重：16×1×5×5
  转置卷积展开：4900×400（4900=14×14×5×5，400=16×5×5）
  MVM：400 → 1，拆9个tile（前8个45维，最后40维）
  展开输入总元素：1,960,000
  scatter/add/crop后输出：1×28×28
  后处理：alpha、bias；无BN；最终clip到[0,1]
```

`dec_tconv5`后没有BN或功率归一化，且九个部分和直接形成像素，因此它是目前最敏感的层。

## 四、物理地址规划

```text
Encoder chip 1
enc_conv1 tile0：逻辑0..24   → 物理行0..24，列0..31，16对差分列
enc_conv2 tile0：逻辑0..47   → 物理行0..47，列32..51
enc_conv2 tile1：逻辑48..95  → 物理行0..47，列52..71
enc_conv2 tile2：逻辑96..143 → 物理行0..47，列72..91
enc_conv5 tile0：逻辑0..44   → 物理行0..44，列92..95
enc_conv5 tile1：逻辑45..89  → 物理行0..44，列96..99

Decoder chip 0
dec_tconv1 tile0：逻辑0..17 → 物理行0..17，列0..19
dec_tconv2 tile0/1：各45维 → 物理行0..44，列20..83
dec_tconv5 tile0..7：各45维 → 物理行0..44，列84..99
dec_tconv5 tile8：40维 → 物理行0..39，列100..101
```

## 五、一个tile如何执行MVM

1. CPU从浮点展开矩阵切出当前tile。
2. CPU计算动态尺度并生成连续内存的`np.int8[sample_count,row_count]`。
3. 若输入维度大于`seg_h`，CPU把逻辑行继续分段；当前分层值为4、8、6和最后一层16等。
4. 每批最多256个样本，调用SDK：

```python
sdk.calculate(q, addr=[row0,col0,height,width],
              it_time=5, data_type=7, expand_mode=1)
```

5. SDK/FPGA将整数输入展开为阵列可接受的有符号脉冲序列。厂商旧参考实现显示展开平面的元素为`-1/0/+1`，反复施加并在数字侧累加；当前硬件加速SDK的具体RTL不可见。
6. 模拟域内，输入脉冲作用于行，单元电流与输入和电导有关，同列电流按物理规律汇加，经积分、采样保持和4位ADC读出。
7. FPGA/SDK返回`int32`数组；`int32`是累加结果的数据容器，不代表ADC具有32位精度。
8. CPU对每个相邻正负物理列做差，再做分段和tile累加，乘回输入动态尺度。
9. CPU恢复三值网络的`alpha`、加bias，再执行固定BN（若该层有）。

## 六、CPU/FPGA/模拟域边界

### CPU（板上ARM/Python/NumPy）

- PNG读取、灰度化、除以255。
- 卷积im2col、转置卷积展开与scatter/add。
- 每tile动态量化与尺度保存。
- 地址、tile、`seg_h`与batch调度。
- 相邻列相减、分段/tile累加、尺度恢复。
- `alpha`、bias、固定BatchNorm。
- 潜变量RMS归一化、AWGN信道仿真。
- 最终裁剪、PNG保存、PSNR/SSIM/MSE。
- 逐tile线性校准和int9两支路数字重组。

### FPGA/SDK数字逻辑

- 芯片选择和阵列控制。
- `expand_mode=1`输入展开与脉冲时序。
- 积分时间控制、ADC采样调度。
- 展开结果的硬件数字累加，返回int32。

### 忆阻器与模拟前端

- `-8/+7`电导状态保存。
- 输入脉冲与电导形成电流贡献。
- 列电流自然汇加。
- 积分、采样保持、4位ADC量化。
- 产生增益、偏置、器件漂移、非线性和噪声。

## 七、int9最低位残差方案

同一实数范围内的高精度int9为：

```text
scale9 = maximum / 255
q9 = round(tile_x / scale9)
q9 = 2*q8 + r，r∈{-1,0,+1}
```

为利用ADC范围，实际第二支路输入`127*r`：

$$Y_9=scale_9\left(2H(q_8)+H(127r)/127\right)$$

两项MVM都由真实忆阻器`calculate(data_type=7)`完成，CPU只负责数字重组。该方案已出现25.108753 dB并在部分相邻对照中超过int8，但热写A/B/A结果仍不稳定，因此目前是“物理上可行、工程上未稳定”。

## 八、可视化HTML必须包含

1. **总数据流泳道图**：CPU、FPGA、RRAM模拟域、ADC四条泳道，动画展示一批数据如何往返。
2. **六层网络卡片**：点击层名显示输入特征形状、展开矩阵、MVM形状、tile数量、BN与后处理。
3. **卷积展开动画**：28×28图像的5×5窗口变成一条25维向量；196个位置形成196×25。
4. **转置卷积动画**：解释1764/4900个局部贡献如何scatter/add回14×14或28×28，而不是把4900误解为4900个输出像素。
5. **差分权重动画**：`+7/-8、-8/+7、相同/相同`如何表示`+1/-1/0`。
6. **输入展开动画**：整数`+3、-2、0`示意展开成若干`+1/-1/0`脉冲平面；旁注实际RTL未公开。
7. **int8/int9开关**：展示`scale8=M/127`与`scale9=M/255`，以及`q9=2q8+r`和残差×127。
8. **48×105权重打包图**：分别显示chip 1 Encoder和chip 0 Decoder的列区间、tile与差分对。
9. **误差链路图**：编程误差→弛豫→电导→列电流→积分→ADC→tile累加→BN/裁剪→PSNR。
10. **硬件体检面板原型**：权重、输入、ADC、MVM、时间、网络、重复性七类指标。
11. **已知/未知标签**：把代码证实、API说明、实验推断、尚待测量用四种颜色明确区分。

## 九、硬件体检字段

```text
权重：错误单元、错误差分对、连续差分误差、权重批次、写后时间
输入：每层/tile的min/max/RMS/零值率/scale/量化误差
ADC：原始码范围、边界命中率、直方图、是否饱和
MVM：理想/读回预测/真实硬件三者的相关性、斜率、偏置、MAE、RMSE
时间：写后0/5/30/120分钟重复读取与MVM
网络：每层误差、逐层消融、最终PSNR/SSIM/MSE
重复性：均值、标准差、最差值、运行顺序
```

## 十、Cursor应读取的代码和资料

板上目录：`/root/He-100_Demo/Simple_MVM/JSCC_binary_inference`

重点代码：

```text
jscc_hot_program_inference.py       六层网络、CPU后处理、实验归档
jscc_crossbar_mvm.py                tile/seg_h/量化/calculate/差分/int9
he100_hardware_contract.py          SDK安全边界与calculate参数
row_column_access_plan.json         六层物理地址
inspect_jscc_dataflow.py            CPU只读数据流检查器
jscc_dataflow_inspection.json       实测形状与统计
jscc_hot_int9_lsb_residual.py       独立int9实验入口
int9_lsb_dec5_calibration.py        int9最后一层校准
```

厂商/对照代码：

```text
/root/He-100_Demo/MNIST/demo.py
/root/He-100_Demo/FashionMNIST/He100_utils.py
/root/He-100_Demo/Simple_MVM/JSCC_inference_clean
/root/He-100_Demo/Simple_MVM/LDPC_0806_1000帧跑通
```

本机Obsidian仓库重点笔记：

```text
20260902_JSCC忆阻器传图24dB突破与复现记录.md
20260903_存算硬件误差链与核心工程壁垒.md
20260903_语义通信存内计算收官总结_int8成功机理与int9实现边界.md
20260903_导师讨论回应_INT8追加第9位的数学成立与硬件边界.md
20260904_现有SDK实现int9最低位残差_首次超过同状态int8.md
模板_忆阻器tile校准身份记录.md
```

## 十一、验收要求

- 全中文，首次出现的英文缩写必须给中文含义。
- 页面可以离线双击打开。
- 不得把4位ADC画成8位或32位ADC。
- 不得把int8描述为固定小数点格式。
- 不得把BN描述为在线自适应校准。
- 不得把`4900×400`描述成权重矩阵；它是转置卷积展开后的样本矩阵，真正逻辑MVM是400→1。
- 不得声称当前int9已经稳定优于int8；应同时展示成功与失败的A/B/A结果。
- 所有数字可追溯到`jscc_dataflow_inspection.json`或实验归档。
