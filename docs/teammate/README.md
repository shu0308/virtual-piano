# 队友 B 分支的文档（只读参考，口径以我们 `docs/` 为准）

> 来源：队友把**自己分支**导出成 `tmp/virtual-piano-main.zip`（已解包在 `_output/teammate/virtual-piano-main`，
> `_output/` 是 gitignore 的）。本节是第 21 轮（P1）"原样收进来"的存档，内容一字未改。
> **冲突时以本仓库 `docs/` 下的文档为准**——他们那条分支比我们**更早**，没有 20 轮迭代的成果。

## 1. 真正要用的只有两份，其余是背景

| 文档 | 用途 |
| --- | --- |
| `B阶段小结.md` | 队友 B（敲击与判定）的阶段小结：检测/判定/校准/评测的设计取舍与坑表，**唯一值得逐条读的** |
| `C模块设计.md` | 音频与曲谱模块设计（时钟/合成/曲谱/变速/素材管线），自述可直接改写成实验报告的"系统设计"与"实验与分析"两章 |

其余 11 份只作立项与调研背景：`选题分析.md`、`调研报告.md`、`实施路线.md`、`分工与计划.md`、
`调研_C_音频与曲谱.md`、`C改进方案.md`、`_notes/01_技术事实笔记.md`、`_notes/02_案例与论文事实笔记.md`、
`_notes/03_市场动态事实笔记.md`、`REPO_README.md`、`CREDITS.md`。

另外两件附带的：`CREDITS.md` 是曲谱/背景素材的署名（原 `assets/charts/CREDITS.md`），
`paper-piano-license.txt` 是 Paper-Piano 项目的许可证原文（接触判定那套 CNN 的出处）。

文件名说明：他们仓库根的 `README.md` 收进来时改名成 **`REPO_README.md`**，否则会和本文件撞名。

## 2. 与本项目的已知冲突（读之前先看这张表）

| 冲突点 | 队友文档里的说法 | 本项目现状（以此为准） | 怎么读 |
| --- | --- | --- | --- |
| **键数** | `B阶段小结.md` 明写"键数口径不一致：A/C 12 键，D/B 25 键"；12 键是按采样来的，25 键是一维等宽占位 | **25 键**（白键 + 黑键，`keymap_audit` 四角无噪声 25/25） | 与 12 键有关的段落一律不适用 |
| **深度口径** | 图像归一化读数：`press_depth_enter=0.018`、`press_depth_exit=0.007` | 桌面**毫米**：`config/dev.json` 里 `press_depth_enter=6.0` / `press_depth_exit=2.5` / `baseline_lift_mm=2.0` | 他们的阈值不能搬过来，连量纲都不同 |
| **3D 深度** | 没有；只有图像平面上的归一化深度，机位一变读数就变 | 有：3D 掌面法向深度 + `world_depth_*` 一组参数（含跳变/陈旧/离群处理） | 他们所有"深度"结论都依赖机位，不适用 |
| **手槽位** | 没有（不区分左右手各占一个"槽"） | 有 hand slot + 手别翻转统计（录屏实测 1.738/s） | 他们的多手场景结论不完整 |
| **部分角标标定** | 没有；标定没接入，25 键等宽只是占位（原文："键位准确率不可信"） | 有：四角/三角/同侧/对角子集标定（45° 键中心误差 0.36~4.81mm） | 他们任何"键位准确率"数字都不能引用 |
| **半键盘** | 没有 | 有（半键盘视图 + 渲染） | — |
| **测试规模** | 60 项（`B阶段小结.md` 自述） | 31 文件 / 515 项 | 两套测试不合并，见 `tests/teammate/README.md` |

## 3. 收进来的代码在哪

本节（`docs/teammate/`）只有文档。代码分三处：

| 路径 | 内容 | 状态 |
| --- | --- | --- |
| `src/core/vision/paper_contact.py` | 40×40 指尖裁片 + `.h5` CNN 推理适配 | 原样搬入；顶层只 `import numpy`，TensorFlow 在 `load()` 里延迟导入 |
| `src/core/vision/fingertip_shadow.py` | 纯 numpy 的"阴影分离"启发式（往后的 P2 用） | 原样搬入，**未接入**任何调用方 |
| `contrib/teammate/` | `train_paper_contact.py`（采集+训练脚本）、`BPart.py`（他们的演示入口）、`requirements.txt`、`pytest.ini` | 参考用，不保证能跑；**不进发布物**（`make_release` 的 `APP_DIRS` 白名单里没有 `contrib`） |
| `tests/teammate/` | 他们的 13 个 `test_*.py` + `conftest.py` + `fixtures/` | **不纳入**一键复跑，见该目录的 `README.md` |

`src/core/vision/__init__.py` **没有改**：它是显式导入，多两个文件不影响 `import src.core.vision`。

## 4. P2 接入 `fingertip_shadow.py` 时要适配什么

它现在**一行都没被调用**，`import` 得到但没人用。P2 真要接进来，这几条得先处理：

1. **坐标域不对**。`has_separated_shadow(image, tip, joint, is_white_key)` 吃的是 `image`（BGR 帧）+ `tip` / `joint`
   的 **MediaPipe 归一化坐标**（函数内部 `* (width, height)` 换成像素）。我们的 `HandFrame` 出的是**桌面毫米**。
   要么把指尖/近端指节用标定投回像素，要么把整个函数改到毫米域（但它的阈值是按像素尺度的亮度梯度假定的，投回像素更省事）。
2. **`is_white_key` 回调得我们自己写**。它的签名是"收一批 `(N,2)` 像素坐标、返回一批 bool"；我们现成的
   `polygon_contains` / `KeyLayout` 都在**毫米域**，中间必须插一步像素→毫米的单应变换。
3. **它只是"非接触"证据，不是敲击检测器**。返回 `True` 的含义是"看到了纸面亮缝 + 明显阴影带 → 判定为**没接触**"，
   用法只能当 `depth gate` 的**额外否决条件**（或日志特征），不能替代我们的 3D 深度判定。
4. **阈值是硬编码的经验值**，且只在他们的纸/光照/摄像头下标定过：亮缝中位数 `≥155`、阴影带落在
   `[0.40×paper, paper-28]`、色彩近似中性（`ptp ≤ 30`）、沿射线步长 `≤2.2px`、搜索 2~12px。
   接进来必须先用我们的录屏重跑一遍看假阳性（`tools/night/offline_eval.py` + `frame_profile.py`）。
5. **只对白键成立**。它的判据建立在"白键 = 亮纸"上，`is_white_key` 就是为了保证取样点落在白键；
   黑键、深色键床、纸张反光过曝这几种情形都没覆盖。
6. **运行时前提**：用了 `np.ptp` 与 `zip(..., strict=True)`，需要 Python ≥ 3.10（我们的 runtime 是 3.13.15，没问题）。

## 5. `paper_contact.py` 的前提（本轮已核实）

- 顶层只 `import numpy` → `& $py -c "import src.core.vision, src.core.vision.paper_contact, src.core.vision.fingertip_shadow"`
  输出 `ok`，且 `tensorflow` **没有**被拉进 `sys.modules`（本轮实测）。
- 真跑需要 TensorFlow **和** 权重 `models/touch_detection_model.h5`；`models/` 是 gitignore 的，
  权重不在仓库、也没随 ZIP 提供 → 现在这份代码只是"能 import、不能用"。
- `fingertip_crop()` 同样吃"图像 + 归一化坐标"，P2 接线时的坐标适配与第 4 节第 1 条相同。
