"""标定质量分级：把"已标定"翻译成四档可操作的提示（良好 / 可用 / 有风险 / 仅半边）。

为什么不能只看一个重投影残差
----------------------------
`aruco.Calibration.is_healthy` 只看 `reproj_err_px` < 3mm（单位其实是毫米）。这个数
只在**角标自己的角点**上量残差，它回答的是"这一次 DLT 拟合得好不好"，不是"键床上的
点会不会被推到邻键上"。两件事之间隔着一个几何量：角标围出的凸包有多大。

- 四个角标围住整张纸，键床在凸包内部，误差不外推；
- 只有三角/两角时，键床有很大一块落在角标连线的外侧，`H` 的透视项由噪声决定，
  残差很小、误差却沿"离角标行多远"发散（见 `src/core/vision/half_keyboard.py` 头）。

`_output/r15_residual_grade.json`（合成针孔相机 + 角点高斯噪声，四角/三角/对角/同侧
各一档，逐键沿键宽取边缘落点）量出来的是：

- 同侧两角 σ=0.5px：残差 p95 只有 0.41mm（比四角的 0.79mm 还小），边缘取点却错
  19.3%（有状态口径 8.0%）；
- 三角 σ=0.5px：残差 p95 0.72mm，边缘取点错 8.1%；同一残差水平下的四角是 0.37%。

也就是说**残差可以"很好看"而映射已经在成片出错**。所以分级必须把"角标数量/分布"
和"残差"叠在一起看：几何决定上限，残差只在四角这一档里做微调。

阈值怎么定的
------------
四角 + 残差 p95 ≤ `GOOD_P95_MM`（1.0mm）算 `good`。依据是同一次测量的分箱：
p95 < 1.0mm 的 10 个格子合计 30,000 个边缘落点里错 11 个（0.037%）；跨过 1.0mm
（1.0~1.5mm，18,000 点）立刻跳到 1.006%，再往上 3.45% / 7.72% / 10.40%。
1.0mm 正好是这条曲线的拐点，也是白键宽（23.5mm）的约 1/24、黑键宽（13.7mm）的约 1/14。

四角但 p95 更大（含"p95 读不到"）算 `usable`：它仍然是能弹的，只是该重标/换机位。
注意 `is_healthy` 的 3mm 门槛放行的最坏格是 45°/σ=3px（RMSE 2.77mm、p95 4.74mm、
边缘误判 15.9%）——这正是"通过了健康检查却成片错键"的那一格，分级把它叫成 `usable`
而不是 `good`。

与半键盘的关系
--------------
`poor`（同侧两角）就是 `half_keyboard.trusted_band_mm` 给的那条可信带：分级只负责
把"只能弹半边"说出来，带子本身仍由 `band_from_meta` 决定，两处不重复计算。
分级**不阻塞**任何东西：`is_healthy` 的真假、标定能不能用、能不能继续弹，全都不变。

和 `partial.py` 的 `quality` 不是同一个东西
-------------------------------------------
`partial.PartialCalibration.quality`（`good`/`risky`/`unusable`）是**标定当时**的
内部判级，判据是"误差传播估计出的键床误差 + 是否同侧"，只会拦掉 `unusable`；
本模块的两档同名（`good`/`risky`）是**显示层**的说法，判据是"角标几何 + 残差 p95"，
比它更保守：三角标在 `partial` 里是 `good`（键床误差估计 0.6mm），在这里是 `risky`
（实测 σ=0.5px 就有 8.1% 边缘误判）。同名不同义，引用数字时别混。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GOOD = "good"
USABLE = "usable"
RISKY = "risky"
POOR = "poor"
UNKNOWN = "unknown"

# 四角 + 残差 p95 ≤ 这个值才算 good。依据见模块头（实测分箱的拐点）。
GOOD_P95_MM = 1.0
# 纸上的角标总数。用满这几个才能声称"几何上不外推"。
FULL_MARKERS = 4
# 至少要两个角标才有平面解（8 个角点 = 16 个方程 > 8 个自由度）。
MIN_MARKERS = 2

LABELS = {
    GOOD: "良好",
    USABLE: "可用",
    RISKY: "有风险",
    POOR: "仅半边",
    UNKNOWN: "未知",
}

# 状态带那一行（684px 宽的状态带里，这一项最多 115px，见 tests/test_calib_grade.py）。
# `unknown` 不给短串：那时什么都不知道，宁可让调用方继续显示原来的残差读数。
BAND_TEXTS = {
    GOOD: "标定良好",
    USABLE: "标定可用·建议重标",
    RISKY: "标定有风险·补角标",
    POOR: "仅半边·补角标",
    UNKNOWN: "",
}


def percentile(values, q: float = 95.0) -> float | None:
    """线性插值分位数（与 `numpy.percentile` 默认口径一致）；无有效值返回 None。

    不用 numpy 是为了让这条判据能脱离任何数值库单测——它只是排序加一次插值。
    """
    data = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * float(q) / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return data[low]
    weight = position - low
    return data[low] + (data[high] - data[low]) * weight


def residual_p95_mm(values) -> float | None:
    """逐点残差（毫米）→ p95；空表或全是非有限值返回 None。"""
    return percentile(values or (), 95.0)


@dataclass(frozen=True, slots=True)
class CalibrationGrade:
    """一次标定的质量分级。`p95_mm` 为 None 表示"残差明细读不到"（不是 0）。"""

    grade: str
    n_markers: int
    p95_mm: float | None = None

    @property
    def label(self) -> str:
        """中文档名：良好 / 可用 / 有风险 / 仅半边 / 未知。"""
        return LABELS.get(self.grade, LABELS[UNKNOWN])

    @property
    def advice(self) -> str:
        """一句中文"下一步做什么"。"""
        return advice_for(self.grade, self.p95_mm)

    @property
    def band_text(self) -> str:
        """状态带用的短串；`unknown`（或未知档）返回空串表示"不画这一项"。"""
        return BAND_TEXTS.get(self.grade, "")

    @property
    def detail_text(self) -> str:
        """诊断页那一行的**值**：`良好（p95 0.79mm，4 个角标）`。

        残差读不到时写"p95 —"而不是编一个 0：0 会让人以为"完美"，而真相是没量。
        """
        p95 = "—" if self.p95_mm is None else f"{self.p95_mm:.2f}mm"
        return f"{self.label}（p95 {p95}，{self.n_markers} 个角标）"

    @property
    def diagnostics_text(self) -> str:
        """整行：`标定质量：良好（p95 0.79mm，4 个角标）`。"""
        return f"标定质量：{self.detail_text}"


def advice_for(grade: str, p95_mm: float | None = None) -> str:
    """每个档位对应的一句下一步。四档各给一条路：直接弹 / 重标或换机位 / 补角标 / 只弹半边。"""
    if grade == GOOD:
        return "直接弹：四角与残差都达标；移动纸或相机后再重标"
    if grade == USABLE:
        if p95_mm is None:
            return "残差明细缺失（多半是旧标定文件）：重标一次就有读数了"
        return "残差偏大：先重标（压平纸、避反光），仍偏大就换机位（抬高相机、减小俯仰）"
    if grade == RISKY:
        return "补一个角标（让第三个或第四个入镜）后重标；现在先弹离角标近的那一段"
    if grade == POOR:
        return "现在只能弹靠角标那半边键床；补第三、第四个角标才能全键盘"
    return "还没有可用标定：点「标定琴键」重标"


def grade_calibration(n_markers: int | None, p95_mm: float | None = None, *,
                      same_side: bool = False) -> CalibrationGrade:
    """角标数 + 残差 p95 → 四档分级（纯函数）。

    判级顺序刻意是"先几何、后残差"：

    1. 角标不足两个（没有平面解，或根本没有标定）→ `unknown`；
    2. 用满四角 → 再看残差 p95：≤ `GOOD_P95_MM` 是 `good`，否则 `usable`；
    3. 三角 → 一律 `risky`：几何上够（16 方程 > 8 自由度）但键床有一段在凸包外，
       实测 σ=0.5px 就有 8.1% 边缘误判，残差再小也救不回来；
    4. 两角 → `poor`（同一侧、有可信带）/ `risky`（对角，没有可关掉的半边）。

    `p95_mm` 非有限（NaN/inf）一律按"读不到"处理，不参与比较。
    """
    count = 0 if n_markers is None else int(n_markers)
    if count < 0:
        count = 0
    value = None if p95_mm is None else float(p95_mm)
    if value is not None and not math.isfinite(value):
        value = None
    if count < MIN_MARKERS:
        return CalibrationGrade(UNKNOWN, count, value)
    if count >= FULL_MARKERS:
        good = value is not None and value <= GOOD_P95_MM
        return CalibrationGrade(GOOD if good else USABLE, count, value)
    if count == 3:
        return CalibrationGrade(RISKY, count, value)
    return CalibrationGrade(POOR if same_side else RISKY, count, value)


def read_meta(meta: dict | None) -> tuple[int, bool, float | None]:
    """`Calibration.meta` → (用到的角标数, 是否同侧两角, 残差 p95)。

    三处字段各有各的来历，缺一个都不能瞎猜：

    - 角标数优先取 `partial.used_ids`（部分标定合帧后的实际使用集），
      退回 `marker_ids`（`calibration_from_marker_corners` 一定写这个）；
    - "同侧两角"唯一可靠的证据是 `partial.trusted_band_mm` 非空——它正是
      `half_keyboard.trusted_band_mm` 算出可信带的那个条件，和"只弹半边"同一件事；
    - 残差 p95 来自 `residual_px`（16/12 个逐点残差，单位毫米）。

    注意 `meta["partial"]` 可能是 `True`（直接调 `partial.calibrate_partial` 的路径），
    不是 dict；那种情况下只认 `marker_ids`，别把 bool 当字典用。
    """
    if not isinstance(meta, dict):
        return 0, False, None
    partial = meta.get("partial")
    partial = partial if isinstance(partial, dict) else {}
    used = partial.get("used_ids") or meta.get("marker_ids") or ()
    try:
        count = len(list(used))
    except TypeError:
        count = 0
    band = partial.get("trusted_band_mm")
    same_side = isinstance(band, (list, tuple)) and len(band) == 2
    return count, same_side, residual_p95_mm(meta.get("residual_px") or ())


def grade_from_meta(meta: dict | None) -> CalibrationGrade:
    """从 `Calibration.meta` 直接分级（App 侧只需要这一层）。"""
    count, same_side, p95 = read_meta(meta)
    return grade_calibration(count, p95, same_side=same_side)


def grade_from_calibration(calibration) -> CalibrationGrade:
    """从 `aruco.Calibration` 分级；`None`（还没标定）→ `unknown`。"""
    if calibration is None:
        return CalibrationGrade(UNKNOWN, 0, None)
    return grade_from_meta(getattr(calibration, "meta", None))


__all__ = [
    "BAND_TEXTS", "CalibrationGrade", "FULL_MARKERS", "GOOD", "GOOD_P95_MM", "LABELS",
    "MIN_MARKERS", "POOR", "RISKY", "UNKNOWN", "USABLE", "advice_for", "grade_calibration",
    "grade_from_calibration", "grade_from_meta", "percentile", "read_meta", "residual_p95_mm",
]
