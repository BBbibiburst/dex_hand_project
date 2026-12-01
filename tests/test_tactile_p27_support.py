import torch

from apps.train_tactile_712d_gan import PATCH_OFFSETS
from apps.train_tactile_p27_support import SupportAmplitudeGenerator, support_losses
from apps.evaluate_tactile_p27_support import amplitude_features, support_features


def test_p27_support_generator_is_discrete_and_full_712d():
    model = SupportAmplitudeGenerator()
    values = torch.randn(4, 4, 712)
    mask, hard, probability, amplitude = model(values, torch.zeros(1, 1, 712))
    assert mask.shape == hard.shape == probability.shape == amplitude.shape == (4, 4, 712)
    assert set(torch.unique(hard).tolist()).issubset({0.0, 1.0})
    assert 1_350_000 < sum(parameter.numel() for parameter in model.parameters()) < 1_550_000


def test_p27_support_losses_are_differentiable():
    torch.manual_seed(0)
    model = SupportAmplitudeGenerator()
    values = torch.randn(6, 4, 712)
    real = torch.rand(6, 4, 712) * (torch.rand(6, 4, 712) > 0.8)
    mask, _, _, amplitude = model(values, torch.zeros(1, 1, 712))
    projections = []
    for index in range(16):
        size = int(PATCH_OFFSETS[index + 1] - PATCH_OFFSETS[index])
        projections.append(torch.randn(4 * size, 3))
    losses = support_losses(mask, torch.nn.functional.softplus(amplitude), real, projections)
    assert set(losses) == {
        "activation_rate",
        "activation_count",
        "binary_pattern",
        "binary_transition",
        "conditional_amplitude",
    }
    total = sum(losses.values())
    total.backward()
    assert torch.isfinite(total)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_p27_diagnostic_features_have_stable_shapes():
    values = torch.rand(5, 4, 712).numpy()
    values[values < 0.8] = 0
    assert amplitude_features(values).shape == (5, 16 * 7)
    assert support_features(values).shape == (5, 16 * 9)
