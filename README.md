# 桌面虚拟钢琴

基于摄像头和 MediaPipe 识别桌面指尖敲击，按曲谱评价演奏正确率。

[分工与实施计划](docs/分工与计划.md)

| 角色 | 目录 | 分支 |
| --- | --- | --- |
| A 感知与标定 | src/core/vision | feature/vision |
| B 判定引擎 | src/core/judge | feature/judge |
| C 音频与曲谱 | src/core/audio | feature/audio |
| D 游戏与 UI | src/app、src/backend | feature/game-ui |

各成员在模块分支开发，通过 Pull Request 合并到 main。提交示例：`feat(vision): 加入 ArUco 四角标定`。

共享数据结构位于 `src/core/types.py`。时间戳以秒为单位，使用音频时钟。开发配置统一放在 `config/dev.json`。
