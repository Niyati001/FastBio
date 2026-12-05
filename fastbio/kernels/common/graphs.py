from typing import Dict, Tuple

import torch


class GraphRunner(torch.nn.Module):
    _fastbio_fused = True

    def __init__(self, module: torch.nn.Module, warmup: int = 3, max_graphs: int = 8):
        super().__init__()
        self.module = module
        self.warmup = warmup
        self.max_graphs = max_graphs
        self._graphs: Dict[Tuple, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._pool = None

    def _key(self, x: torch.Tensor) -> Tuple:
        return (tuple(x.shape), x.dtype, x.device.index)

    def _capture(self, x: torch.Tensor):
        static_in = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup):
                self.module(static_in)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=self._pool):
            static_out = self.module(static_in)
        return g, static_in, static_out

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda or torch.is_grad_enabled():
            return self.module(x)
        key = self._key(x)
        if key not in self._graphs:
            if len(self._graphs) >= self.max_graphs:
                return self.module(x)
            self._graphs[key] = self._capture(x)
        g, static_in, static_out = self._graphs[key]
        static_in.copy_(x)
        g.replay()
        return static_out.clone()
