"""imgchromanoise 核心 API（初始未实现，仅标准库）。"""


class ChromaNoise:
    def __init__(self, strength):
        """构造"""
        raise NotImplementedError

    def split(self, rgb):
        """Y/C 分离"""
        raise NotImplementedError

    def apply(self, rgb):
        """去噪"""
        raise NotImplementedError
