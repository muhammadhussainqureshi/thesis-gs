"""New Gaussians start with their scale exactly at the upper bound; they must still be able to change size and shape."""
import torch

from thesis_gs.gaussians import GaussianField, clamp_pass_edge


def test_gradient_passes_at_the_edges():
    x = torch.tensor([0.2, 0.35, 1.0, 2.0, 2.1], requires_grad=True)
    y = clamp_pass_edge(x, 0.35, 2.0)
    assert torch.equal(y.detach(), x.detach().clamp(0.35, 2.0))
    y.sum().backward()
    assert x.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_initial_scales_receive_a_gradient():
    f = GaussianField(3, (8, 16, 16), h=6)
    p = f.make(torch.tensor([[4.0, 8.0, 8.0]]), 2.0, torch.tensor([0.5])).requires_grad_(True)
    f.render(p).pow(2).sum().backward()
    assert (p.grad[0, 3:6].abs() > 0).all()
