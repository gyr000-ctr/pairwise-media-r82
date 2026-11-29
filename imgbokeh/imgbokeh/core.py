"""imgbokeh 核心 API（初始未实现，仅标准库）。"""


class Bokeh:
    def __init__(self, radius, blades):
        """构造"""
        raise NotImplementedError

    def kernel(self):
        """核"""
        raise NotImplementedError

    def apply(self, image):
        """散景"""
        raise NotImplementedError
