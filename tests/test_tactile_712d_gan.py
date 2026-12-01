import numpy as np
import torch

from apps.train_tactile_712d_gan import (
    PATCH_OFFSETS,
    PatchAwareDiscriminator,
    PatchAwareGenerator,
    real_to_sim_order,
)


def test_real_to_sim_order_preserves_712_values():
    source = np.arange(712, dtype=np.float32)[None]
    mapped = real_to_sim_order(source)
    assert mapped.shape == (1, 712)
    assert sorted(mapped[0].tolist()) == list(range(712))
    assert mapped[0, PATCH_OFFSETS[14]] == 0  # Real thumb tip becomes simulated thumb tip.


def test_patch_aware_generator_and_discriminator_contract():
    values = torch.zeros(3, 4, 712)
    generator = PatchAwareGenerator(window=4)
    discriminator = PatchAwareDiscriminator()
    generated = generator(values, torch.zeros(3, generator.noise))
    assert generated.shape == values.shape
    assert torch.isfinite(generated).all()
    assert discriminator(generated).shape == (3,)


def test_generator_initial_residual_is_identity():
    values = torch.randn(2, 4, 712).clamp(-4, 4)
    generator = PatchAwareGenerator(window=4)
    generated = generator(values, torch.zeros(2, generator.noise))
    torch.testing.assert_close(generated, values)
