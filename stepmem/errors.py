"""StepMem 异常类型。"""

from __future__ import annotations


class StepMemError(Exception):
    """StepMem 的基础异常。"""


class HiddenStateUnavailableError(StepMemError):
    """无法获取最后一层隐藏状态。

    步骤切分与检索键都依赖 ``output_hidden_states=True`` 的输出；极少数
    自定义模型/后端可能不返回隐藏状态。
    """


class ContextOverflowError(StepMemError):
    """上下文长度超过模型可处理的上限。"""


class StoreError(StepMemError):
    """向量存储读写失败。"""


class DimensionMismatchError(StoreError):
    """查询键/存储键的维度与索引维度不一致。"""
