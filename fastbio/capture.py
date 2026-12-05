from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

Sample = Tuple[Tuple[Any, ...], Dict[str, Any]]


def _detach(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_detach(v) for v in x)
    if isinstance(x, dict):
        return {k: _detach(v) for k, v in x.items()}
    return x


class InputCapture:
    def __init__(self, paths: Sequence[str], max_samples: int = 2):
        self.paths = set(paths)
        self.max_samples = max_samples
        self._store: Dict[str, List[Sample]] = {p: [] for p in paths}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def attach(self, model: nn.Module) -> None:
        for path, mod in model.named_modules():
            if path not in self.paths:
                continue

            def hook(m, args, kwargs, _p=path):
                bucket = self._store[_p]
                if len(bucket) < self.max_samples:
                    bucket.append((_detach(args), _detach(kwargs)))

            self._handles.append(mod.register_forward_pre_hook(hook, with_kwargs=True))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def samples(self, path: str) -> List[Sample]:
        return self._store.get(path, [])
