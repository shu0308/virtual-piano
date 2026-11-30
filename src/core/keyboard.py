"""25 键键盘的几何映射。

约定：琴键在画面横向均匀排布，编号 0~24 从左到右递增。B 部分只关心
“指尖横坐标 x 落在哪个键”，因此这里只维护一维布局；如果日后 UI 要做
真实钢琴的黑白键宽度，可以替换 ``KeyboardLayout`` 的子类而不影响检测器。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass  # 用不可变数据类描述布局

from .config import NUM_KEYS  # 键数从全局配置取，保证与判定引擎一致


@dataclass(frozen=True, slots=True)  # 布局是纯数据，冻结后可安全共享
class KeyboardLayout:  # 一维均匀键盘布局
    """均匀排布的键盘布局。

    默认把归一化横坐标 [0, 1] 均分成 25 段，每段对应一个键。
    """

    num_keys: int = NUM_KEYS  # 键的数量，默认 25
    x_min: float = 0.0  # 键盘最左侧的归一化横坐标
    x_max: float = 1.0  # 键盘最右侧的归一化横坐标

    def __post_init__(self) -> None:  # 构造后校验布局参数
        if self.num_keys <= 0:  # 键数必须为正
            raise ValueError("num_keys 必须为正整数")  # 防止后面除零
        if not (self.x_max > self.x_min):  # 右边界必须严格大于左边界
            raise ValueError("x_max 必须大于 x_min")  # 防止键宽为 0 或负数

    @property
    def key_width(self) -> float:  # 单个琴键的归一化宽度
        """一个琴键占用的横向宽度。"""
        return (self.x_max - self.x_min) / self.num_keys  # 总宽度均分

    def key_at(self, x: float) -> int:  # 把横坐标映射为键号
        """返回横坐标 x 命中的键号（越界时钳制到 0 或 num_keys-1）。"""
        relative = (x - self.x_min) / self.key_width  # 换算成“第几个键宽”的浮点位置
        index = int(relative // 1)  # 向下取整得到键号（x 位于段内即可）
        if index < 0:  # 落在键盘左侧之外
            return 0  # 钳制到最左键，避免负索引
        if index >= self.num_keys:  # 落在键盘右侧之外
            return self.num_keys - 1  # 钳制到最右键
        return index  # 正常范围内直接返回

    def inside(self, x: float) -> bool:  # 判断横坐标是否真的在键盘范围内
        """x 是否位于 [x_min, x_max) 内。"""
        return self.x_min <= x < self.x_max  # 右边界取开区间，避免 1.0 被算成 26 号键

    def bounds(self, key: int) -> tuple[float, float]:  # 取某个键的左右边界
        """返回键号 key 的 [左边界, 右边界)，越界时抛错。"""
        if not (0 <= key < self.num_keys):  # 键号必须在合法范围
            raise IndexError(f"键号越界: {key}")  # 明确报错便于排查
        left = self.x_min + key * self.key_width  # 左边界 = 起点 + 键号×键宽
        return left, left + self.key_width  # 右边界 = 左边界 + 键宽

    def center(self, key: int) -> float:  # 取某个键的中心横坐标
        """返回键号 key 的中心横坐标，便于测试与可视化。"""
        left, right = self.bounds(key)  # 先取左右边界
        return (left + right) / 2.0  # 取中点


DEFAULT_LAYOUT = KeyboardLayout()  # 默认 25 键均匀布局，供检测器直接使用
