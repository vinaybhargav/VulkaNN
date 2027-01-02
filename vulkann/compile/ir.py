"""
Symbolic Shape Graph IR (`SymInt`, `ProxyTensor`, `IRGraph`) for @vulkann.compile v2.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SymInt:
    """Symbolic integer dimension (e.g. batch B, sequence S, height H, width W)."""

    name: str
    hint: int = 1

    def __mul__(self, other: int | SymInt) -> SymExpr:
        return SymExpr("mul", self, other)

    def __rmul__(self, other: int | SymInt) -> SymExpr:
        return SymExpr("mul", other, self)

    def __add__(self, other: int | SymInt) -> SymExpr:
        return SymExpr("add", self, other)

    def __radd__(self, other: int | SymInt) -> SymExpr:
        return SymExpr("add", other, self)

    def eval(self, env: dict[str, int]) -> int:
        return int(env.get(self.name, self.hint))


@dataclass(frozen=True)
class SymExpr:
    op: str
    lhs: int | SymInt | SymExpr
    rhs: int | SymInt | SymExpr

    def __mul__(self, other: int | SymInt | SymExpr) -> SymExpr:
        return SymExpr("mul", self, other)

    def __rmul__(self, other: int | SymInt | SymExpr) -> SymExpr:
        return SymExpr("mul", other, self)

    def eval(self, env: dict[str, int]) -> int:
        a = self.lhs.eval(env) if hasattr(self.lhs, "eval") else int(self.lhs)
        b = self.rhs.eval(env) if hasattr(self.rhs, "eval") else int(self.rhs)
        if self.op == "mul":
            return a * b
        if self.op == "add":
            return a + b
        raise ValueError(f"Unsupported SymExpr op: {self.op}")


@dataclass
class GraphBreak:
    file: str
    line: int
    reason: str


@dataclass
class IRNode:
    op: str
    inputs: list[int]
    out_id: int
    shape: tuple[int | SymInt | SymExpr, ...]
    dtype: str = "float32"
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class IRGraph:
    input_ids: list[int] = field(default_factory=list)
    input_shapes: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    param_tensors: dict[int, Any] = field(default_factory=dict)
    nodes: list[IRNode] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    graph_breaks: list[GraphBreak] = field(default_factory=list)
    symbolic_dims: dict[str, int] = field(default_factory=dict)
    _next_id: int = 0

    def new_id(self) -> int:
        vid = self._next_id
        self._next_id += 1
        return vid

    def add_graph_break(self, reason: str) -> None:
        frame = inspect.currentframe()
        caller = frame.f_back.f_back if (frame and frame.f_back and frame.f_back.f_back) else None
        fname = caller.f_code.co_filename if caller else "<unknown>"
        lineno = caller.f_lineno if caller else 0
        self.graph_breaks.append(GraphBreak(file=fname, line=lineno, reason=reason))


class ProxyTensor:
    """Symbolic tracer proxy recording tensor operations into an IRGraph."""

    def __init__(
        self,
        graph: IRGraph,
        vid: int,
        shape: tuple[Any, ...],
        dtype: str = "float32",
        device_str: str = "vk:0",
    ):
        self._graph = graph
        self._vid = vid
        self.shape = tuple(shape)
        self.dtype_name = dtype
        self.device_str = device_str

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def _bin(self, op: str, other: Any) -> ProxyTensor:
        if isinstance(other, (int, float)):
            oid = self._graph.new_id()
            self._graph.nodes.append(
                IRNode(
                    op=f"scalar_{op}",
                    inputs=[self._vid],
                    out_id=oid,
                    shape=self.shape,
                    dtype=self.dtype_name,
                    attrs={"scalar": float(other)},
                )
            )
            return ProxyTensor(self._graph, oid, self.shape, self.dtype_name, self.device_str)
        if not isinstance(other, ProxyTensor):
            self._graph.add_graph_break(f"Unsupported operand {type(other).__name__} in {op}")
            raise RuntimeError(f"Graph break: unsupported operand in {op}")
        oid = self._graph.new_id()
        out_shape = self.shape if len(self.shape) >= len(other.shape) else other.shape
        self._graph.nodes.append(
            IRNode(
                op=op,
                inputs=[self._vid, other._vid],
                out_id=oid,
                shape=out_shape,
                dtype=self.dtype_name,
            )
        )
        return ProxyTensor(self._graph, oid, out_shape, self.dtype_name, self.device_str)

    def _unary(self, op: str) -> ProxyTensor:
        oid = self._graph.new_id()
        self._graph.nodes.append(
            IRNode(op=op, inputs=[self._vid], out_id=oid, shape=self.shape, dtype=self.dtype_name)
        )
        return ProxyTensor(self._graph, oid, self.shape, self.dtype_name, self.device_str)

    def __add__(self, other):
        return self._bin("add", other)

    def __radd__(self, other):
        return self._bin("add", other)

    def __sub__(self, other):
        return self._bin("sub", other)

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            oid = self._graph.new_id()
            self._graph.nodes.append(
                IRNode(
                    op="rsub_scalar",
                    inputs=[self._vid],
                    out_id=oid,
                    shape=self.shape,
                    dtype=self.dtype_name,
                    attrs={"scalar": float(other)},
                )
            )
            return ProxyTensor(self._graph, oid, self.shape, self.dtype_name, self.device_str)
        return other._bin("sub", self)

    def __mul__(self, other):
        return self._bin("mul", other)

    def __rmul__(self, other):
        return self._bin("mul", other)

    def __truediv__(self, other):
        return self._bin("div", other)

    def __neg__(self):
        return self._unary("neg")

    def relu(self):
        return self._unary("relu")

    def gelu(self):
        return self._unary("gelu")

    def silu(self):
        return self._unary("silu")

    def sigmoid(self):
        return self._unary("sigmoid")

    def tanh(self):
        return self._unary("tanh")

    def exp(self):
        return self._unary("exp")

    def log(self):
        return self._unary("log")

    def sqrt(self):
        return self._unary("sqrt")

    def __matmul__(self, other: ProxyTensor) -> ProxyTensor:
        return self.matmul(other)

    def matmul(self, other: ProxyTensor) -> ProxyTensor:
        if not isinstance(other, ProxyTensor):
            self._graph.add_graph_break("matmul with non-ProxyTensor")
            raise RuntimeError("Graph break: matmul with non-ProxyTensor")
        out_shape = tuple(list(self.shape[:-1]) + [other.shape[-1]])
        oid = self._graph.new_id()
        self._graph.nodes.append(
            IRNode(
                op="matmul",
                inputs=[self._vid, other._vid],
                out_id=oid,
                shape=out_shape,
                dtype=self.dtype_name,
            )
        )
        return ProxyTensor(self._graph, oid, out_shape, self.dtype_name, self.device_str)

    def sum(self, dim: int | None = None, keepdim: bool = False) -> ProxyTensor:
        oid = self._graph.new_id()
        if dim is None:
            out_shape: tuple[Any, ...] = (1,) if keepdim else ()
        else:
            d = dim if dim >= 0 else dim + len(self.shape)
            s = list(self.shape)
            if keepdim:
                s[d] = 1
            else:
                s.pop(d)
            out_shape = tuple(s)
        self._graph.nodes.append(
            IRNode(
                op="sum",
                inputs=[self._vid],
                out_id=oid,
                shape=out_shape,
                dtype=self.dtype_name,
                attrs={"dim": dim, "keepdim": keepdim},
            )
        )
        return ProxyTensor(self._graph, oid, out_shape, self.dtype_name, self.device_str)

    def mean(self, dim: int | None = None, keepdim: bool = False) -> ProxyTensor:
        oid = self._graph.new_id()
        if dim is None:
            out_shape: tuple[Any, ...] = (1,) if keepdim else ()
        else:
            d = dim if dim >= 0 else dim + len(self.shape)
            s = list(self.shape)
            if keepdim:
                s[d] = 1
            else:
                s.pop(d)
            out_shape = tuple(s)
        self._graph.nodes.append(
            IRNode(
                op="mean",
                inputs=[self._vid],
                out_id=oid,
                shape=out_shape,
                dtype=self.dtype_name,
                attrs={"dim": dim, "keepdim": keepdim},
            )
        )
        return ProxyTensor(self._graph, oid, out_shape, self.dtype_name, self.device_str)

    def reshape(self, *new_shape) -> ProxyTensor:
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        oid = self._graph.new_id()
        self._graph.nodes.append(
            IRNode(
                op="reshape",
                inputs=[self._vid],
                out_id=oid,
                shape=tuple(new_shape),
                dtype=self.dtype_name,
            )
        )
        return ProxyTensor(self._graph, oid, tuple(new_shape), self.dtype_name, self.device_str)

    def item(self):
        self._graph.add_graph_break("Data-dependent .item() call inside compiled region")
        raise RuntimeError("Graph break: .item() not supported in symbolic trace")

    def __bool__(self):
        self._graph.add_graph_break("Data-dependent Python branch on Tensor truthiness")
        raise RuntimeError("Graph break: data-dependent branch")
