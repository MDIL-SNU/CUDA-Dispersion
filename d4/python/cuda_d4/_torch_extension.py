"""Load the optional PyTorch operators for the D4 device API."""

from functools import cache
from pathlib import Path


@cache
def load_extension():
    import torch
    from torch.utils.cpp_extension import load

    package = Path(__file__).resolve().parent
    headers = (
        package if (package / 'cudad4.h').is_file() else package.parents[1] / 'src'
    )
    load(
        name='cuda_d4_torch_ops',
        sources=[str(package / '_torch_ops.cpp')],
        extra_include_paths=[str(headers)],
        is_python_module=False,
        with_cuda=True,
    )
    return torch.ops.cuda_d4
