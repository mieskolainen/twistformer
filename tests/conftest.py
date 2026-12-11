# Physics and workflow validation
#
# mikael.mieskolainen@cern.ch (2026)

import torch
import pytest


@pytest.fixture(autouse=True)
def small_cpu_tests():
    """
    Isolate random generators, CPU threads, CUDA precision and compiled model caches
    """
    torch.compiler.reset()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cudnn = getattr(torch.backends, "cudnn", None)
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    controls = []
    for target in (matmul, getattr(cudnn, "conv", None), getattr(cudnn, "rnn", None)):
        if target is not None and hasattr(target, "fp32_precision"):
            controls.append((target, "fp32_precision", target.fp32_precision))
    if not controls:
        for target in (matmul, cudnn):
            if target is not None and hasattr(target, "allow_tf32"):
                controls.append((target, "allow_tf32", target.allow_tf32))
    yield
    for target, attr, original in controls:
        if getattr(target, attr) != original:
            setattr(target, attr, original)
