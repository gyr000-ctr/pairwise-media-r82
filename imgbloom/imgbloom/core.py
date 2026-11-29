"""imgbloom 核心 API（初始未实现，仅标准库）。"""


class Bloom:
    def __init__(self, threshold, levels):
        """构造"""
        raise NotImplementedError

    def pyramid(self, image):
        """金字塔"""
        raise NotImplementedError

    def apply(self, image, strength):
        """泛光"""
        raise NotImplementedError
