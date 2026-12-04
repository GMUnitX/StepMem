"""隐藏状态探针与步骤边界判定。

每个生成 token 的最后一层隐藏状态既充当步骤的检索/存储键，也充当边界信号：
``StepTracker`` 以纯 NumPy 状态机计算相邻 token 隐藏状态的余弦相似度，
低于 ``boundary_threshold`` 即切分步骤，不依赖具体模型，便于单元测试。
整个过程只依赖隐藏状态，与注意力实现无关，因此 SDPA / FlashAttention
均可正常工作。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import SteppingConfig


def cosine_similarity(
    a: Optional[np.ndarray], b: Optional[np.ndarray], eps: float = 1e-8
) -> Optional[float]:
    """两个向量的余弦相似度。

    返回 ``None`` 表示无法比较（任一为 ``None``、零向量或非有限值）。
    """
    if a is None or b is None:
        return None
    av = np.asarray(a, dtype=np.float32).reshape(-1)
    bv = np.asarray(b, dtype=np.float32).reshape(-1)
    if av.shape != bv.shape or av.size == 0:
        return None
    if not (np.all(np.isfinite(av)) and np.all(np.isfinite(bv))):
        return None
    na = float(np.linalg.norm(av))
    nb = float(np.linalg.norm(bv))
    if na < eps or nb < eps:
        return None
    sim = float(np.dot(av, bv) / (na * nb))
    return max(-1.0, min(1.0, sim))


@dataclass
class ClosedStep:
    """已完成步骤的不可变快照。"""

    index: int
    start_position: int
    end_position: int
    token_ids: list[int]
    key: np.ndarray
    start_reason: str
    start_similarity: Optional[float]


@dataclass
class StepDecision:
    """一次 ``observe`` 的判定结果。"""

    started: bool
    closed: Optional[ClosedStep]
    similarity: Optional[float]
    reason: str  # initial | threshold | max_tokens | ""
    step_index: int


class StepTracker:
    """逐 token 的步骤切分状态机。

    生命周期::

        tracker = StepTracker(config)
        decision = tracker.observe(position, token_id, hidden)
        ...
        final_step = tracker.finish()

    第一个被观察的 token 永远开启第一个步骤，其隐藏状态既是
    查询键也是该步骤的存储键。
    """

    def __init__(self, config: SteppingConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._index = -1
        self._start_pos = 0
        self._start_key: Optional[np.ndarray] = None
        self._start_reason = ""
        self._start_sim: Optional[float] = None
        self._token_ids: list[int] = []
        self._last_hidden: Optional[np.ndarray] = None
        self._last_pos = 0
        self._finished = False

    @property
    def has_open_step(self) -> bool:
        return self._index >= 0 and not self._finished

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def current_token_count(self) -> int:
        return len(self._token_ids)

    @property
    def current_start_position(self) -> int:
        return self._start_pos

    def _begin(
        self,
        position: int,
        hidden: Optional[np.ndarray],
        reason: str,
        similarity: Optional[float],
    ) -> None:
        self._index += 1
        self._start_pos = int(position)
        self._start_key = (
            None
            if hidden is None
            else np.asarray(hidden, dtype=np.float32).reshape(-1).copy()
        )
        self._start_reason = reason
        self._start_sim = similarity
        self._token_ids = []

    def _close(self, end_position: int) -> ClosedStep:
        return ClosedStep(
            index=self._index,
            start_position=self._start_pos,
            end_position=int(end_position),
            token_ids=list(self._token_ids),
            key=self._start_key.copy() if self._start_key is not None else None,
            start_reason=self._start_reason,
            start_similarity=self._start_sim,
        )

    def observe(
        self,
        position: int,
        token_id: int,
        hidden: Optional[np.ndarray],
    ) -> StepDecision:
        """观察一个刚生成并完成前向的 token。

        hidden 为 None 或不可用时不会触发边界（探针信号缺失），但步骤
        照常推进；正常流程下引擎保证隐藏状态可用。
        """
        if self._finished:
            raise RuntimeError("StepTracker.finish() 之后不能再 observe")
        position = int(position)
        token_id = int(token_id)
        if hidden is not None:
            hidden = np.asarray(hidden, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(hidden)):
                raise ValueError("hidden state 包含 NaN/Inf")

        # 第一个 token：强制开启第一个步骤。
        if self._index < 0:
            self._begin(position, hidden, "initial", None)
            self._token_ids.append(token_id)
            self._last_hidden = hidden
            self._last_pos = position
            return StepDecision(
                started=True,
                closed=None,
                similarity=None,
                reason="initial",
                step_index=self._index,
            )

        similarity = cosine_similarity(self._last_hidden, hidden)

        reason = ""
        if self.config.max_step_tokens and len(self._token_ids) >= self.config.max_step_tokens:
            reason = "max_tokens"
        elif (
            similarity is not None
            and similarity < self.config.boundary_threshold
            and len(self._token_ids) >= self.config.min_step_tokens
        ):
            reason = "threshold"

        if reason:
            closed = self._close(self._last_pos)
            self._begin(position, hidden, reason, similarity)
            self._token_ids.append(token_id)
            self._last_hidden = hidden
            self._last_pos = position
            return StepDecision(
                started=True,
                closed=closed,
                similarity=similarity,
                reason=reason,
                step_index=self._index,
            )

        self._token_ids.append(token_id)
        self._last_hidden = hidden
        self._last_pos = position
        return StepDecision(
            started=False,
            closed=None,
            similarity=similarity,
            reason="",
            step_index=self._index,
        )

    def finish(self) -> Optional[ClosedStep]:
        """结束生成，返回尚未关闭的步骤（没有则返回 None）。"""
        if self._finished:
            return None
        self._finished = True
        if self._index < 0 or not self._token_ids:
            return None
        return self._close(self._last_pos)
