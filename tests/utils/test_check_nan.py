# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from tensordict import TensorDict

import pytest

from rsl_rl.utils import check_nan


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_check_nan_reports_affected_output(device: str) -> None:
    """Batched validation preserves finite outputs and boolean endings and identifies every NaN source."""
    observations = TensorDict(
        {"policy": torch.zeros(8, 3, device=device), "terrain": torch.ones(8, 7, device=device)}, [8]
    )
    rewards = torch.ones(8, device=device)
    dones = torch.zeros(8, dtype=torch.bool, device=device)
    check_nan(observations, rewards, dones)
    # Some environments return numeric endings; NaNs there must still be detected.
    numeric_dones = dones.float()
    numeric_dones[-1] = torch.nan
    with pytest.raises(ValueError, match="dones"):
        check_nan(observations, rewards, numeric_dones)
    for source, tensor in [
        ("policy", observations["policy"]),
        ("terrain", observations["terrain"]),
        ("rewards", rewards),
    ]:
        tensor.flatten()[-1] = torch.nan
        with pytest.raises(ValueError, match=source):
            check_nan(observations, rewards, dones)
        tensor.flatten()[-1] = 0
    check_nan(observations, rewards, dones)
