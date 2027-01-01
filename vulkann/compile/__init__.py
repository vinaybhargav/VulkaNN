"""
VulkaNN `@vulkann.compile` v2: Symbolic Shapes (`SymInt`), in-process
`libslang` fusion, static buffer liveness aliasing, and `explain()`.
"""

from __future__ import annotations

import functools
import types
from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

from .. import _vulkann_backend as _backend
from ..tensor import Device, Tensor, resolve_device
from .fusion import ExecutableStep, FusedKernelSpec, fuse_graph
from .ir import GraphBreak, IRGraph, ProxyTensor, SymInt
from .liveness import LivenessReport, compute_liveness_aliasing


@dataclass
class ExplainReport:
    """Structured diagnostic report returned by `vulkann.compile.explain()`."""

    graph_breaks: list[GraphBreak]
    fused_kernels: list[FusedKernelSpec]
    liveness: LivenessReport
    compile_count: int
    symbolic_dims: dict[str, int]

    def __str__(self) -> str:
        lines = [
            f"=== VulkaNN Compile Explain (compiles={self.compile_count}, symbolic_dims={self.symbolic_dims}) ===",
            f"Graph Breaks: {len(self.graph_breaks)}",
        ]
        for gb in self.graph_breaks:
            lines.append(f"  - {gb.file}:{gb.line}: {gb.reason}")
        lines.append(f"Fused Slang Kernels: {len(self.fused_kernels)}")
        for fk in self.fused_kernels:
            lines.append(
                f"  - {fk.name} ({' -> '.join(fk.ops)}, spirv={fk.spirv_bytes}B, cache_hit={fk.cache_hit})"
            )
        lines.append(
            f"Liveness Aliasing: naive={self.liveness.naive_peak_bytes}B -> "
            f"aliased={self.liveness.aliased_peak_bytes}B "
            f"(savings={self.liveness.savings_pct:.1f}%)"
        )
        return "\n".join(lines)


@dataclass
class _CompiledPlan:
    graph: IRGraph
    steps: list[ExecutableStep]
    fused_kernels: list[FusedKernelSpec]
    liveness: LivenessReport
    output_is_single: bool
    workspace_cache: dict[tuple[int, int], Tensor]


def _trace_symbolic(
    fn: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Optional[_CompiledPlan]:
    graph = IRGraph()
    proxy_args: list[Any] = []
    sym_idx = 0

    for arg in args:
        if isinstance(arg, Tensor):
            vid = graph.new_id()
            graph.input_ids.append(vid)
            sym_shape = []
            for d_i, dim in enumerate(arg.shape):
                if d_i < 2 and len(arg.shape) >= 2:
                    sname = f"S{sym_idx}"
                    sym_idx += 1
                    graph.symbolic_dims[sname] = int(dim)
                    sym_shape.append(SymInt(sname, int(dim)))
                elif len(arg.shape) == 1 and d_i == 0:
                    sname = f"S{sym_idx}"
                    sym_idx += 1
                    graph.symbolic_dims[sname] = int(dim)
                    sym_shape.append(SymInt(sname, int(dim)))
                else:
                    sym_shape.append(int(dim))
            graph.input_shapes[vid] = tuple(sym_shape)
            proxy_args.append(
                ProxyTensor(graph, vid, tuple(sym_shape), arg.dtype.name, str(arg.device))
            )
        else:
            proxy_args.append(arg)

    try:
        out = fn(*proxy_args, **kwargs)
    except Exception as exc:
        if not graph.graph_breaks:
            graph.add_graph_break(f"Trace exception: {exc}")
        return _CompiledPlan(
            graph=graph,
            steps=[],
            fused_kernels=[],
            liveness=compute_liveness_aliasing(graph),
            output_is_single=True,
            workspace_cache={},
        )

    if isinstance(out, ProxyTensor):
        graph.output_ids = [out._vid]
        output_is_single = True
    elif isinstance(out, (tuple, list)) and all(isinstance(x, ProxyTensor) for x in out):
        graph.output_ids = [x._vid for x in out]
        output_is_single = False
    else:
        graph.add_graph_break(f"Unsupported output type {type(out).__name__}")
        return _CompiledPlan(
            graph=graph,
            steps=[],
            fused_kernels=[],
            liveness=compute_liveness_aliasing(graph),
            output_is_single=True,
            workspace_cache={},
        )

    steps, fused_kernels = fuse_graph(graph)
    liveness = compute_liveness_aliasing(graph)
    return _CompiledPlan(
        graph=graph,
        steps=steps,
        fused_kernels=fused_kernels,
        liveness=liveness,
        output_is_single=output_is_single,
        workspace_cache={},
    )


def _exec_eager_ir_node(node, env_tensors: dict[int, Tensor]) -> Tensor:
    op = node.op
    ins = [env_tensors[i] for i in node.inputs]
    if op == "add":
        return ins[0] + ins[1]
    if op == "sub":
        return ins[0] - ins[1]
    if op == "mul":
        return ins[0] * ins[1]
    if op == "div":
        return ins[0] / ins[1]
    if op == "neg":
        return -ins[0]
    if op == "matmul":
        return ins[0] @ ins[1]
    if op == "sum":
        return ins[0].sum(dim=node.attrs.get("dim"), keepdim=node.attrs.get("keepdim", False))
    if op == "mean":
        return ins[0].mean(dim=node.attrs.get("dim"), keepdim=node.attrs.get("keepdim", False))
    if op == "reshape":
        return ins[0].reshape(*ins[0].shape)
    if op in ("relu", "gelu", "silu", "sigmoid", "tanh", "exp", "log", "sqrt"):
        return getattr(ins[0], op)()
    sc = float(node.attrs.get("scalar", 0.0))
    if op == "scalar_add":
        return ins[0] + sc
    if op == "scalar_sub":
        return ins[0] - sc
    if op == "scalar_mul":
        return ins[0] * sc
    if op == "scalar_div":
        return ins[0] / sc
    if op == "rsub_scalar":
        return sc - ins[0]
    raise RuntimeError(f"Unsupported IR op: {op}")


def _run_plan(plan: _CompiledPlan, args: tuple[Any, ...]) -> Any:
    env_tensors: dict[int, Tensor] = {}
    arg_idx = 0
    for arg in args:
        if isinstance(arg, Tensor):
            vid = plan.graph.input_ids[arg_idx]
            env_tensors[vid] = arg
            arg_idx += 1

    for step in plan.steps:
        if step.kind == "fused" and step.fused is not None:
            spec = step.fused
            in_tensors = [env_tensors[i] for i in spec.input_ids]
            ref = in_tensors[0]
            out = Tensor(
                _backend.NativeTensor(list(ref.shape), ref._native.device_id, ref.dtype.name),
                device=ref.device,
                requires_grad=False,
            )
            native_list = [t._native for t in in_tensors] + [out._native]
            _backend.jit_dispatch_fused(
                ref._native.device_id, spec.source, spec.entry_point, native_list, int(ref.numel)
            )
            env_tensors[spec.out_id] = out
        elif step.node is not None:
            env_tensors[step.node.out_id] = _exec_eager_ir_node(step.node, env_tensors)

    if plan.output_is_single:
        return env_tensors[plan.graph.output_ids[0]]
    return tuple(env_tensors[oid] for oid in plan.graph.output_ids)


def compile(fn: Optional[Callable] = None, *, device: Optional[Union[str, Device]] = None):
    """Compile a function or `nn.Module` using SymInt tracing, libslang fusion, and VulkanGraph."""
    from ..graph import (
        VulkanGraph,
        _clone_tree_static,
        _copy_tree_into_static,
        _find_vk_device,
        _shape_dtype_key,
    )
    from ..nn import DataParallel, Module

    if fn is None:
        return lambda f: compile(f, device=device)

    if isinstance(fn, DataParallel):
        compile(fn.module, device=device)
        for rep, dev_id in zip(getattr(fn, "_replicas", []), getattr(fn, "device_ids", [])):
            if rep is not fn.module:
                compile(rep, device=dev_id)
        return fn

    if isinstance(fn, Module):
        mod = fn
        unbound_fwd = mod.forward.__func__ if hasattr(mod.forward, "__func__") else mod.forward

        @functools.wraps(unbound_fwd)
        def module_wrapper(self_mod, *args, **kwargs):
            from ..autograd import is_grad_enabled

            target_dev = _find_vk_device(args, kwargs)
            if target_dev is None and device is not None:
                d = resolve_device(device)
                if d.type == "vk":
                    target_dev = d
            if target_dev is None:
                return unbound_fwd(self_mod, *args, **kwargs)

            # During training with requires_grad parameters, keep autograd tape intact
            if is_grad_enabled() and any(p.requires_grad for p in self_mod.parameters()):
                return unbound_fwd(self_mod, *args, **kwargs)

            cache = getattr(self_mod, "_vulkann_graph_cache", None)
            if cache is None:
                cache = {}
                self_mod._vulkann_graph_cache = cache

            key = (_shape_dtype_key(args), _shape_dtype_key(kwargs))
            if key in cache:
                graph, static_args, static_out = cache[key]
                if graph is None:
                    return unbound_fwd(self_mod, *args, **kwargs)
                _copy_tree_into_static(args, static_args)
                graph.replay()
                return static_out

            _ = unbound_fwd(self_mod, *args, **kwargs)
            static_args = _clone_tree_static(args)
            graph = VulkanGraph(target_dev)
            try:
                with graph:
                    static_out = unbound_fwd(self_mod, *static_args, **kwargs)
            except Exception:
                graph.release()
                cache[key] = (None, None, None)
                return unbound_fwd(self_mod, *args, **kwargs)

            if graph.num_dispatches == 0:
                graph.release()
                cache[key] = (None, None, None)
                return static_out

            cache[key] = (graph, static_args, static_out)
            graph.replay()
            return static_out

        mod.forward = types.MethodType(module_wrapper, mod)
        return mod

    graph_cache: dict[Any, tuple[Optional[VulkanGraph], Any, Any]] = {}
    symbolic_plan: list[Optional[_CompiledPlan]] = [None]
    trace_attempted = [False]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        target_dev = _find_vk_device(args, kwargs)
        if target_dev is None and device is not None:
            d = resolve_device(device)
            if d.type == "vk":
                target_dev = d

        if target_dev is None:
            return fn(*args, **kwargs)

        # Try SymInt symbolic trace + libslang fusion once when no autograd grad is needed
        any_req_grad = any(isinstance(a, Tensor) and a.requires_grad for a in args)
        if not trace_attempted[0] and not kwargs and not any_req_grad:
            trace_attempted[0] = True
            plan = _trace_symbolic(fn, args, kwargs)
            if plan is not None and not plan.graph.graph_breaks and len(plan.fused_kernels) > 0:
                symbolic_plan[0] = plan

        if symbolic_plan[0] is not None and not any_req_grad and not kwargs:
            return _run_plan(symbolic_plan[0], args)

        # Static-shape VulkanGraph capture/replay fallback (supports nn.Module params & autograd)
        key = (_shape_dtype_key(args), _shape_dtype_key(kwargs))
        if key in graph_cache:
            graph, static_args, static_out = graph_cache[key]
            if graph is None:
                return fn(*args, **kwargs)
            _copy_tree_into_static(args, static_args)
            graph.replay()
            return static_out

        _ = fn(*args, **kwargs)
        static_args = _clone_tree_static(args)
        graph = VulkanGraph(target_dev)
        try:
            with graph:
                static_out = fn(*static_args, **kwargs)
        except Exception:
            graph.release()
            graph_cache[key] = (None, None, None)
            return fn(*args, **kwargs)

        if graph.num_dispatches == 0:
            graph.release()
            graph_cache[key] = (None, None, None)
            return static_out

        graph_cache[key] = (graph, static_args, static_out)
        graph.replay()
        return static_out

    def _explain(*sample_args, **sample_kwargs) -> ExplainReport:
        plan = symbolic_plan[0]
        if plan is None and sample_args:
            plan = _trace_symbolic(fn, sample_args, sample_kwargs)
        if plan is None:
            empty_g = IRGraph()
            plan = _CompiledPlan(
                graph=empty_g,
                steps=[],
                fused_kernels=[],
                liveness=compute_liveness_aliasing(empty_g),
                output_is_single=True,
                workspace_cache={},
            )
        return ExplainReport(
            graph_breaks=list(plan.graph.graph_breaks),
            fused_kernels=list(plan.fused_kernels),
            liveness=plan.liveness,
            compile_count=int(_backend.jit_compile_count()),
            symbolic_dims=dict(plan.graph.symbolic_dims),
        )

    wrapper._vulkann_graph_cache = graph_cache
    wrapper._vulkann_symbolic_plan = symbolic_plan
    wrapper.explain = _explain
    return wrapper


def explain(fn: Callable, *sample_args, **sample_kwargs) -> ExplainReport:
    """Return an ExplainReport for a compiled or uncompiled function/module."""
    if hasattr(fn, "explain") and callable(fn.explain):
        return fn.explain(*sample_args, **sample_kwargs)
    from ..nn import Module

    if isinstance(fn, Module) and hasattr(fn.forward, "explain"):
        return fn.forward.explain(*sample_args, **sample_kwargs)
    plan = _trace_symbolic(fn, sample_args, sample_kwargs)
    assert plan is not None
    return ExplainReport(
        graph_breaks=list(plan.graph.graph_breaks),
        fused_kernels=list(plan.fused_kernels),
        liveness=plan.liveness,
        compile_count=int(_backend.jit_compile_count()),
        symbolic_dims=dict(plan.graph.symbolic_dims),
    )


compile.explain = explain  # type: ignore[attr-defined]
__all__ = ["SymInt", "ExplainReport", "compile", "explain"]
