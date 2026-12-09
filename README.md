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
- 跑测试：`Get-ChildItem tests\test_*.py | ForEach-Object { & $py -X utf8 $_.FullName }`（当前 150 项）

## 两个现场开关

- **F2**：在"3D 口径"与"图像口径（改动前）"之间切换，不重启摄像头、不重新标定。
- `config/dev.json` → `ui.view_mode = "split"`：界面回退成改动前的分屏布局。

## 边界

本机**没有摄像头**，所以精度类结论都只到"合成相机模型 + 录屏帧"层面；真机验证清单见晨报 §6。
`_v7_extract/` 是原始解压件，未改动；`_output/` 是产物（不入库）。
