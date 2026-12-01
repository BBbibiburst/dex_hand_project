import numpy as np
import torch

from apps.train_tactile_712d_gan import PatchAwareGenerator
from apps.train_tactile_p26_objectives import DomainMLP, direct_losses


def test_p26_domain_heads_and_direct_losses_are_differentiable():
    torch.manual_seed(0)
    generator = PatchAwareGenerator(window=4)
    sim = torch.randn(8, 4, 712).clamp(-4, 4)
    real = torch.randn(8, 4, 712).clamp(-4, 4)
    fake = generator(sim)
    projection = torch.randn(4 * 712, 8)
    projection /= projection.norm(dim=0, keepdim=True)
    losses = direct_losses(fake, real, projection, torch.zeros(1, 1, 712))
    assert set(losses) == {
        "sliced_wasserstein",
        "patch_statistics",
        "soft_sparsity",
        "taxel_quantiles",
        "temporal",
    }
    total = sum(losses.values())
    total.backward()
    assert any(parameter.grad is not None for parameter in generator.parameters())
    assert torch.isfinite(total)
    assert DomainMLP(4 * 712)(fake.detach().flatten(1)).shape == (8,)


def test_p26_patch_contract_remains_full_712d():
    values = np.zeros((2, 4, 712), dtype=np.float32)
    model = PatchAwareGenerator(window=4)
    with torch.inference_mode():
        output = model(torch.from_numpy(values))
    assert tuple(output.shape) == (2, 4, 712)
    assert sum(parameter.numel() for parameter in model.parameters()) == 1_472_928
