"""imggrain 核心 API（初始未实现，仅标准库）。"""


class Grain:
    def __init__(self, strength, seed):
        """构造"""
        raise NotImplementedError

    def variance(self, luma):
        """方差"""
        raise NotImplementedError

    def apply(self, image):
        """加颗粒"""
        raise NotImplementedError
