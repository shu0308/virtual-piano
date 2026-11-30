# 曲目来源与授权

全部曲目来自 [The Mutopia Project](https://www.mutopiaproject.org/)，该站点的乐谱与
MIDI 预览均为 **Public Domain** 或 **Creative Commons** 授权，可自由下载、修改、
分发、演奏与录制（详见各条目页面标注的许可证）。

| 本地文件 | 作品 | 来源 |
|---|---|---|
| `ode.mid` | Beethoven, *Ode to Joy* | https://www.mutopiaproject.org/ftp/BeethovenLv/ode/ode.mid |
| `minuet.mid` | Bach (attr. Petzold), *Minuet in G*, BWV Anh. 118 | https://www.mutopiaproject.org/ftp/BachJS/BWVAnh118/BWV-118/BWV-118.mid |
| `greensleeves.mid` | Traditional, *Greensleeves* | https://www.mutopiaproject.org/ftp/Traditional/greensleeves/greensleeves.mid |
| `amazing.mid` | Traditional, *Amazing Grace* | https://www.mutopiaproject.org/ftp/Traditional/amazing-mutopia/amazing-mutopia.mid |

重新获取：`python scripts/fetch_charts.py`。

## 与本项目的适配

这些 MIDI 是多声部钢琴曲，而本项目只有 12 个键（C4–B4），因此：

- 使用 `--melody` 只保留每个时刻的最高音（skyline 旋律提取），得到单声部旋律；
- 使用 `--fold` 把越界的音按八度折回 C4–B4；
- 每首曲子的实际可用音符数见 `docs/` 中的统计或运行 `python -m src.core.audio.midi --stats <file> --fold --melody`。
