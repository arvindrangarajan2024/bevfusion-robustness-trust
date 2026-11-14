"""FGSM and PGD on the camera images only (model weights are never changed).

Both attacks are untargeted L-infinity attacks in [0, 1] pixel space. `loss_fn(images)`
must return a scalar that is HIGHER when detection is WORSE; see `detection_loss` for
the default (it suppresses confident detections).

The model must be differentiable w.r.t. the images. BEVFusionModel.preprocess has to
keep the graph (no .numpy() round-trips) for this to work. See the README fallback note
about the LiDAR branch.
"""
from __future__ import annotations

from typing import Callable

import torch


def fgsm(images: torch.Tensor, loss_fn: Callable[[torch.Tensor], torch.Tensor],
         eps: float) -> torch.Tensor:
    """One-step attack: x' = clip(x + eps * sign(grad))."""
    x = images.clone().detach().requires_grad_(True)
    loss = loss_fn(x)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(images: torch.Tensor, loss_fn: Callable[[torch.Tensor], torch.Tensor],
        eps: float, alpha: float | None = None, steps: int = 10,
        random_start: bool = True) -> torch.Tensor:
    """Iterative FGSM projected back onto the eps-ball around the clean images."""
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    clean = images.clone().detach()
    x = clean.clone()
    if random_start:
        x = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x.requires_grad_(True)
        loss = loss_fn(x)
        grad, = torch.autograd.grad(loss, x)
        x = x.detach() + alpha * grad.sign()
        x = torch.min(torch.max(x, clean - eps), clean + eps).clamp(0, 1)
    return x.detach()


def detection_loss(scores: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
    """Untargeted 'vanishing' loss: minimise the confidence of every detection above threshold.

    `scores` are the raw heatmap/class scores from the detection head before NMS
    (they need grad). Returning the negative sum means gradient *ascent* on this loss
    pushes scores down.
    """
    mask = scores > threshold
    if not mask.any():
        return scores.sum() * 0.0
    return -scores[mask].sum()
