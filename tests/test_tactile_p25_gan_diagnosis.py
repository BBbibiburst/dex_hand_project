import numpy as np
import torch

from apps.diagnose_tactile_p25_gan import feature_families, parameter_change, parameter_snapshot
from apps.train_tactile_712d_gan import PatchAwareGenerator


def test_zero_residual_generator_is_identity_and_reports_updates():
    torch.manual_seed(1)
    model = PatchAwareGenerator(window=4)
    values = torch.randn(3, 4, 712).clamp(-8, 8)
    with torch.inference_mode():
        assert torch.equal(model(values, torch.zeros(3, model.noise)), values)
    before = parameter_snapshot(model)
    with torch.no_grad():
        model.decoders[0][-1].bias.add_(0.1)
    change = parameter_change(before, model)
    assert change["changed_parameters"] > 0
    assert change["module_l2"]["decoders"] > 0


def test_feature_families_preserve_sample_count_and_patch_contract():
    values = np.zeros((5, 4, 712), dtype=np.float32)
    values[:, :, :32] = 1.0
    families = feature_families(values)
    assert families["full_712d_time"].shape == (5, 4 * 712)
    assert families["amplitude"].shape == (5, 16 * 6)
    assert families["sparsity"].shape == (5, 16 * 2)
    assert families["temporal"].shape == (5, 16 * 2)
    assert families["patch_00"].shape == (5, 4 * 32)
    assert families["patch_15"].shape == (5, 4 * 112)
