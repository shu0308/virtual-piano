# 队友 B 分支的测试（pytest 风格，不纳入一键复跑）

> 来源：队友自己分支的 `tests/`（导出 ZIP `tmp/virtual-piano-main.zip`）。第 21 轮（P1）原样收进来，**内容未改**。
> 只作参考：这里放的是"他们当时怎么测"，不是我们需要维护的东西。

## 为什么放在子目录、为什么不进一键复跑

我们的一键复跑用的是 **`tests/test_*.py` 逐文件跑、glob 不递归**
（`tools/night/run_all.py` 里 `(ROOT / "tests").glob("test_*.py")`）。
把这批文件放根目录会被一起扫进去，而它们：

- 是 **pytest 风格**（`conftest.py` + 普通 `assert` + fixture），我们的 31 个文件全是 `unittest` 风格；
- **面向 B 分支的旧 API**：`src.core.tap_detector.TapDetector`、`src.core.session.PianoSession`、
  `src.core.simulate.render_session`、`src.core.detector_types`、`src.core.keyboard.DEFAULT_LAYOUT`、
  `src.app.keyboard.KeyboardLayout` 等等——这些模块我们**都有、但签名和行为已经被 20 轮迭代改过**；
- 隐含 **12/25 键、图像归一化深度、无槽位/无部分标定**那套旧口径（见 `../README.md` 第 2 节）。

放 `tests/teammate/` 之后，我们的全量扫描（不递归）看不到它们，
**31 文件 / 515 项**的结果不受影响。

## 清单

| 文件 | 说明 |
| --- | --- |
| `conftest.py` | 把仓库根塞进 `sys.path`。注意：`ROOT = parents[1]` 是按他们 `tests/` 的深度算的，搬到 `tests/teammate/` 之后会算成 `<repo>/tests`，单独跑之前要先改成 `parents[2]` |
| `test_calibration.py` | `OffsetCalibrator`（中位数+MAD 校准） |
| `test_camera_play.py` | `src.app.camera_play` + `src.app.keyboard.KeyboardLayout` |
| `test_clock.py` | `AudioClock` |
| `test_evaluation.py` | `evaluate()` 混淆矩阵 |
| `test_judge.py` | `JudgeEngine` 判定/诊断 |
| `test_midi.py` | 曲谱解析（用到 `fixtures/twinkle.mid`） |
| `test_rules.py` | 判定窗口与规则 |
| `test_session.py` | `PianoSession` 端到端 |
| `test_synth.py` | 采样合成 |
| `test_tap_detector.py` | `TapDetector` + `simulate.render_session` |
| `test_tempo.py` | 变速（`render_variants` 等） |
| `test_types_and_layout.py` | 数据结构 + 25 键布局 |
| `test_vision.py` | ArUco / 标定（会跑 `calibrate_from_image`） |
| `fixtures/tap-events.json`、`fixtures/twinkle.mid` | 他们 `fixtures/` 里的两个文件，放子目录是为了不和我们的 `fixtures/` 重名 |

共 **13 个 `test_*.py`** + `conftest.py` + 2 个 fixture。

## 想单独跑怎么办

1. **先装 pytest**：本机 runtime（`_v7_extract/.../runtime/python.exe`）里**没有** pytest，
   `python -m pytest --version` 直接报 `No module named pytest`（本轮实测）。装在一个单独的
   虚拟环境里，别污染便携包那个 runtime。
2. **修 `ROOT`**：`conftest.py` 的 `parents[1]` 改成 `parents[2]`，否则 `config/dev.json`、`fixtures/` 全找不到。
3. **适配 API**：上面那些模块我们都有，但契约已经变了（例如检测器的深度口径从"图像归一化"改成
   "桌面毫米 3D"，`config/dev.json` 里 `press_depth_enter` 是 `6.0` 而不是他们的 `0.018`）。
   **断言会红是预期的**——这些文件只是历史参考，不要为了让它们变绿去改 `src/`。
4. 别把 `pytest.ini` 从 `contrib/teammate/` 拷到仓库根：它的 `testpaths = tests` 会把我们的 31 个
   `unittest` 文件也一起收集，两套混跑没有意义。
