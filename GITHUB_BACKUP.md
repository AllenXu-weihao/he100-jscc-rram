# GitHub 备份说明

本地工作区：`D:\JSCC`  
远程仓库：https://github.com/AllenXu-weihao/he100-jscc-rram  
分支：`main`  
账号：`AllenXu-weihao`

这是 2026-10-12 第一次备份。仓库按私有库创建。本机直连 `github.com:443` 经常超时，推送时走本机代理 `127.0.0.1:10808`（与 `C:\Users\123\Desktop\boshufuxing` 那次相同）。

这份备份是 **He-100 上 JSCC（联合信源信道编码）存内计算** 的本机工作区：交接、可视化、本机已拷回的实验归档和笔记。它 **不是** 板上正在跑的 `/root/He-100_Demo/Simple_MVM/JSCC_binary_inference` 热写目录。本机 `JSCC_binary_inference/` 是另一套 NumPy 二值位平面仿真，不要和板上热写推理混为一谈。

## 远程里有什么

收录目录：

- `codex_to_cursor/`：Codex → Cursor 交接（索引、数据流、int9 时序、协作约定、当前实验状态）
- `cursor_to_codex/`：Cursor → Codex 回传（待确认问题、`9.4答复.md`）
- `visualization/`：离线中文 HTML（数据流、int9 四种拆分、两支路与九 tile 时序）
- `experiments/`：20260908–20260909 复现 / 消融笔记（本机结论，不是板上 weight 整包）
- `board_readonly_snapshot/`：若存在，则为板上 Python/JSON 的只读快照
- `JSCC_20260903_233758_580051/`：9.4 int9 热写整网已拷回本机的权重与 metrics（板上路径见下）
- `JSCC_20260902_002000_506068/`：更早一次本机归档
- `JSCC_binary_inference/`：本机功能仿真，不是板上 SDK 热写入口
- `INT8扩展INT9精度讨论.md`、`9.4答复` 相关说明、`CURSOR_HANDOFF_*.md`

## 板上权威存档（不在这个 GitHub 里自动同步）

根目录：

`/root/He-100_Demo/Simple_MVM/JSCC_binary_inference/weight_actually/`

| 实验 | 板上目录 | 本机是否已有完整拷贝 |
|---|---|---|
| 9.4 int9 热写整网（PSNR 25.604311 dB；归档名可能显示 9.3） | `weight_actually/JSCC_20260903_233758_580051` | 有：`D:\JSCC\JSCC_20260903_233758_580051\` |
| 同批输出目录 | `jscc_hot_int9_lsb_best_20260904` | 无整包 |
| 9.8 int9 复现 | `weight_actually/JSCC_20260908_201918_886010` | 无 weight 整包，只有 `experiments/20260908_int9_best_reproduce/` 笔记 |

单次 25.60 dB **不能**写成 int9 已稳定优于 int8。不要把 16.71 / 19.08 dB 当成今天的测量。

## 远程没有、只留在本机的

| 路径或类型 | 原因 |
|---|---|
| `.obsidian/` | 编辑器缓存 |
| `BOSHUFUXING/` | 指向桌面波束赋形工作区的接合/副本，已有独立仓库 `upa128-he100-beamforming` |
| `.env`、密钥 | 秘密 |
| 板上尚未 scp 回来的 `JSCC_20260908_*` 权重整包 | 本机没有完整文件 |

GitHub 单文件上限 **100 MB**。当前本机 zip/rar 只有几十 KB，没有超过 100 MB 的文件进库。

## 以后怎么推

```powershell
cd D:\JSCC
git add -A
git status
git commit -m "说明这次改了什么"
$env:HTTPS_PROXY = "http://127.0.0.1:10808"
git push
```

注意：

- 第一次跟踪远程用 `git push -u origin main`，不要写成 `main]`（多一个方括号会报 `src refspec main does not match any`）。
- 若提示连不上 `github.com:443`，先开本机代理，再设 `HTTPS_PROXY`。探测端口是 `10808`；Clash / v2rayN 改过端口就把数字换掉。
- 不要用 `git push --force` 推 `main`，除非你明确要改写 GitHub 上的历史。
- 新文件接近或超过 100 MB 先不要 `git add`。
- Cursor 约定：不要把板上运行主线、校准 JSON 的「正在使用的板卡副本」从这边改回去；这个仓库只备份本机工作区。

## 从 GitHub 再拉下来

```powershell
$env:HTTPS_PROXY = "http://127.0.0.1:10808"
git clone https://github.com/AllenXu-weihao/he100-jscc-rram.git
```

克隆下来的是本机 JSCC 工作区。板上实时阵列状态、未拷回的 9.8 权重整包，以及桌面波束赋形工程，都不在这个库里。
