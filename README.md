# vp-night · 夜间迭代工作副本

这是 `V7_261202VirtualPiano-Windows-x64-TapFix` 源码的**工作副本**（独立 git 仓库），
2026-12-08 夜到 12-09 凌晨在这里做了三件事：

1. 敲击判定的"下压深度"改成与相机机位无关的口径（MediaPipe 手部 3D 世界坐标的掌面法向投影）；
2. 缺角标时不再直接失败：三角照常可用、同侧两角自动切"半键盘模式"；
3. 前端：摄像头常驻、播放页常驻侧边栏、上下两组键盘合并成一套。

## 先读哪个

| 想干什么 | 看这里 |
| --- | --- |
| 快速了解改了什么、还要验证什么 | `docs/晨报-20261209.md`（§1 一页结论 → §6 验证清单） |
| 合回自己的仓库 | `docs/如何合并-20261209.md`（补丁在 `docs/patches/`） |
| 转给队友 | `docs/交接-给队友-20261209.md` |
| 过程日志与改动清单 | `docs/NIGHT_SHIFT_20261208.md` |
| 复跑所有验证 | `python -m tools.night.run_all` |

## 两条环境命令（Windows PowerShell）

```powershell
$py = "E:\大二上\pyhton小组作业\_v7_extract\V2_261202VirtualPiano-Windows-x64-TapFix\VirtualPiano\runtime\python.exe"
$env:PYTHONPATH = "E:\大二上\pyhton小组作业\vp-night"
```

- 起 App：`& $py -X utf8 -m src.app.main`（等价双击原包的 `Start-Piano.bat`）
- 跑测试：`Get-ChildItem tests\test_*.py | ForEach-Object { & $py -X utf8 $_.FullName }`（当前 45 个文件 / 970 项）
- 看版本：`& $py -X utf8 -m src.app.main --version`
- 看能不能跑：`& $py -X utf8 -m src.app.main --selfcheck`（加 `--camera` 才真探摄像头）
- 离线量麦克风辅助：`& $py -X utf8 -m tools.night.mic_study`（合成音频块，不开麦克风）

## 发布物（工作副本里双击 `Start-Piano.bat` 会失败，这是设计如此）

`Start-Piano.bat` 调的是 `%~dp0runtime\python.exe`，而仓库**不含** `runtime/` 与 `models/`
（内嵌 Python 与 7.8MB 手部模型都在原始便携版里，`models/` 被 .gitignore 排除）。要双击运行，
先组装一个发布目录：

```powershell
& $py -X utf8 -m tools.night.make_release --no-runtime           # 只组装代码（秒级，联调用）
& $py -X utf8 -m tools.night.make_release --zip --force           # 完整组装（约 7 分钟 / 391MB）
```

产物在 `_output/release/VirtualPiano-<版本>-win64/`，根目录三份元数据各管一件事：

| 文件 | 给谁看 | 里面是什么 |
| --- | --- | --- |
| `build_info.json` | 程序 | 版本/提交/构建时间/实算的文件数与字节数；打 zip 时还有 `zip_sha256`（`--version` 读它） |
| `MANIFEST.sha256` | 校验 | 每个文件的 `<sha256>  <字节数>  <相对路径>`，一行一个、按路径排序（不含清单自己） |
| `RELEASE_NOTES.md` | 人 | 这一版改了什么 + 怎么验（正文摘自 `docs/CHANGELOG.md` 当前版本那一段，没有就退化成极简摘要） |

**拿到包怎么确认它没坏**：逐文件比对清单（只读，不改任何文件）——

```powershell
& $py -X utf8 -m tools.night.make_release --verify _output\release\VirtualPiano-1.1.0-win64
```

退出码 `0` = 每个文件的 sha256 与字节数都对得上；`1` = 有**缺失 / 改动 / 多余**，逐条列出来
（清单缺了、目录不存在也只给中文说明 + 1，不抛栈）。只看单个文件可以
`certutil -hashfile src\app\main.py SHA256` 对着那一行比。口径、zip 快照与分工见
`docs/NIGHT_SHIFT_20261208.md` §35。

进目录双击 `Start-Piano.bat` 即可，`SelfCheck.bat` 是同一套自检的 GUI-free 入口。

## 现场开关

- **F2**：在"3D 口径"与"图像口径（改动前）"之间切换，不重启摄像头、不重新标定。
- **练习页 →「对齐节拍」**：跟着 8 声嘀敲一遍，实测出这台机器该填的 `offset_ms`
  （4.5 秒；结果**自动存进 `config/user.json`**，下次启动仍生效，见 `docs/配置说明.md`）。
- **练习页 →「节拍器」与「设A/设B/循环」**：前者给稳定的参考拍（默认关，40～200 拍/分），
  后者把一小段圈起来反复练（默认关，成绩不清零，只多一句"第几轮"）。
  速度、开关、A-B 区间和上次弹的曲目都会存下来，下次打开还在。
- **曲库（跟灯教学 / 看谱练习）**：8 首内置单音曲下面多了一排 `assets/charts/*.mid`
  ——奇异恩典、绿袖子、小步舞曲、欢乐颂（双声部）。MIDI 里的双音按 key 升序展平成
  相邻的两个待弹音（乐谱格上标"和弦"），拍数按文件首个速度折算；文件缺失或解析失败
  只少那一首，曲库页那行变红说明原因，内置 8 首不受影响（口径见 `docs/NIGHT_SHIFT_20261208.md` §24）。
- **诊断页 →「保存当前设置」/「恢复默认设置」**：前者把此刻生效的值落盘，后者删掉
  `config/user.json` 并让**当前会话**立刻回到出厂值（不用重启）。
- `config/dev.json` → `ui.view_mode = "split"`：界面回退成改动前的分屏布局
  （`user.json` 里存过视图模式时以它为准：用户的当场选择比出厂值更明确）。
- **麦克风辅助敲击**（`config/dev.json` → `"mic": {"enabled": true}`，第 30 轮）：纸键模式下
  额外开一条**输入**流，视觉漏判的那一下用敲击声补一个音（视觉仍是主路）。环境太吵会自动停用，
  自己弹的琴声不会自激。**怎么关**：把 `mic.enabled` 改成 `false`（或删掉整个 `mic` 段，
  或设环境变量 `VP_NO_MIC=1`）——关掉后整条链路与接线前逐位相同；诊断页「摄像头（实时）」
  那一行右面写着它的状态（`开 · 底噪 -58dB` / `噪声太大已停` / `无设备` / `权限失败`）。
  口径与真机验证见 `docs/NIGHT_SHIFT_20261208.md` §27。

## 边界

本机**有**摄像头（实测 1280×720@30fps、打开约 1.0s、检测 10.6ms/帧），但**精度**类结论仍只到
"合成相机模型 + 录屏回放"层面——真人敲击的命中率/误触率还没有标注数据；真机验证清单见晨报 §6 与 §11.5。
`_v7_extract/` 是原始解压件，未改动；`_output/` 是产物（不入库）。
