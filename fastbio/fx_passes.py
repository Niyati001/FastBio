import logging
import operator
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from fastbio import ops
from fastbio.config import Config

log = logging.getLogger("fastbio")

_MATMUL = {torch.matmul, torch.bmm, operator.matmul}
_SOFTMAX = {F.softmax, torch.softmax}
_GELU = {F.gelu}


def _is_call(n: fx.Node, targets) -> bool:
    return n.op == "call_function" and n.target in targets


def _is_method(n: fx.Node, name: str) -> bool:
    return n.op == "call_method" and n.target == name


def _single_user(n: fx.Node) -> bool:
    return len(n.users) == 1


def _scale_of(n: fx.Node) -> Tuple[Optional[fx.Node], Optional[float]]:
    if _is_call(n, {operator.mul, torch.mul}) and isinstance(n.args[1], (int, float)):
        return n.args[0], float(n.args[1])
    if _is_call(n, {operator.truediv, torch.div}) and isinstance(n.args[1], (int, float)):
        return n.args[0], 1.0 / float(n.args[1])
    return n, None


def fuse_attention(gm: fx.GraphModule) -> int:
    count = 0
    for node in list(gm.graph.nodes):
        if not _is_call(node, _MATMUL):
            continue
        probs, v = node.args[0], node.args[1]
        if not isinstance(probs, fx.Node) or not _is_call(probs, _SOFTMAX) or not _single_user(probs):
            continue
        scores, scale = _scale_of(probs.args[0])
        if not isinstance(scores, fx.Node) or not _is_call(scores, _MATMUL):
            continue
        q, kt = scores.args
        if not (isinstance(kt, fx.Node) and (_is_method(kt, "transpose") or _is_call(kt, {torch.transpose}))):
            continue
        k = kt.args[0]
        with gm.graph.inserting_before(node):
            fused = gm.graph.call_function(ops.attention, (q, k, v), {"scale": scale})
        node.replace_all_uses_with(fused)
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


def fuse_linear_gelu(gm: fx.GraphModule) -> int:
    count = 0
    modules = dict(gm.named_modules())
    for node in list(gm.graph.nodes):
        if not _is_call(node, _GELU):
            continue
        src = node.args[0]
        if not (isinstance(src, fx.Node) and src.op == "call_module" and _single_user(src)):
            continue
        lin = modules.get(src.target)
        if not isinstance(lin, nn.Linear):
            continue
        with gm.graph.inserting_before(node):
            w = gm.graph.get_attr(f"{src.target}.weight")
            b = gm.graph.get_attr(f"{src.target}.bias") if lin.bias is not None else None
            fused = gm.graph.call_function(ops.linear_gelu, (src.args[0], w, b))
        node.replace_all_uses_with(fused)
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


PASSES = {
    "fused_attention": fuse_attention,
    "fused_linear_gelu": fuse_linear_gelu,
}


def run_fx_passes(
    model: nn.Module, cfg: Config, example_inputs: Optional[Sequence[Any]] = None
) -> Tuple[nn.Module, Dict[str, int]]:
    applied: Dict[str, int] = {}
    for name, mod in list(model.named_children()):
        if getattr(mod, "_fastbio_fused", False):
            continue
        try:
            gm = fx.symbolic_trace(mod)
        except Exception:
            sub, sub_applied = run_fx_passes(mod, cfg, None)
            for k, v in sub_applied.items():
                applied[k] = applied.get(k, 0) + v
            continue
        changed = 0
        for pname, fn in PASSES.items():
            if not cfg.enabled(pname):
                continue
            n = fn(gm)
            if n:
                applied[pname] = applied.get(pname, 0) + n
                changed += n
        if changed:
            gm.recompile()
            setattr(model, name, gm)
    return model, applied
