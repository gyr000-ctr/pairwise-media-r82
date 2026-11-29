"""imgstreak 核心 API（初始未实现，仅标准库）。"""


class Streak:
    def __init__(self, length, decay, angle):
        """构造"""
        raise NotImplementedError

    def kernel(self):
        """核"""
        raise NotImplementedError

    def apply(self, image, strength):
        """条纹"""
        raise NotImplementedError
