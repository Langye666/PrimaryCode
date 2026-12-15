"""Training-only losses for a two-head flow decoder. Requires PyTorch >= 2.1.

All flows are source-to-target displacements (x, y), in full-resolution pixels.
Loss weights and the split thresholds below are initial values to ablate.
No ground-truth grouping, label gathering, or loss computation runs at inference.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def _mean(x: Tensor, mask: Tensor) -> Tensor:
    return x.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def _blocks(x: Tensor) -> Tensor:
    """[B,H,W,...] -> [B,(H/8)*(W/8),64,...], row-major in both grids."""
    b, h, w = x.shape[:3]
    tail = x.shape[3:]
    return (x.reshape(b, h // 8, 8, w // 8, 8, *tail).transpose(2, 3)
            .reshape(b, -1, 64, *tail))


def _robust(diff: Tensor) -> Tensor:
    # Charbonnier endpoint loss, zero at a correct prediction.
    return (diff.square().sum(-1) + 1e-4).sqrt() - 0.01


def _fine_nll(out, hits, ids, tx, ty, match, mask):
    """Supervise the actual factorized distribution at GT hits only.

    Source codes are indexed by /8 cell then /4 subcell. Target codes use
    /16 cell then /4 subcell. mass is the normalizer already computed by AV.
    A /4 subcell may have several destination labels, weighted by pixel count.
    This path is for training only. No /4 by /4 probability matrix is built.
    """
    a = out["source_codes"].float()
    b = out["target_codes"].float()
    mass = out["mass"].float()
    B, M = a.shape[:2]
    patch_offset = (ty // 4).long().remainder(4) * 4 + (tx // 4).long().remainder(4)
    addresses = ids * 16 + _blocks(patch_offset.masked_fill(~match, 0))
    target = b.reshape(B,-1,16).gather(
        1, addresses.reshape(B,-1,1).expand(-1,-1,16)).reshape(B,M,8,8,16)
    source = a.reshape(B,M,2,2,16).repeat_interleave(4,2).repeat_interleave(4,3)
    dot = (source * target).sum(-1).reshape(B,1,M,64)
    den = mass.reshape(B,2,M,2,2).repeat_interleave(4,3).repeat_interleave(4,4)
    log_cond = dot.clamp_min(1e-12).log() - den.reshape(B,2,M,64).clamp_min(1e-12).log()
    return _mean(math.log(2.0) - (hits + log_cond).logsumexp(1), mask)


@torch.no_grad()
def _two_motions(flow: Tensor, mask: Tensor):
    """Conservative two-mode pseudo-labels from visible GT displacements.

    Split on motion, never on destination patch IDs. A translating surface can
    straddle two target patches even though it has just one motion.
    """
    def center(m):
        return ((flow * m[..., None]).sum(-2, keepdim=True)
                / m.sum(-1, keepdim=True).clamp_min(1)[..., None])

    def dist(c):
        return (flow - c).square().sum(-1)

    def farthest(c):
        idx = dist(c).masked_fill(~mask, -1).argmax(-1, keepdim=True)
        return flow.gather(-2, idx[..., None].expand(-1, -1, -1, 2))

    a = farthest(center(mask))
    b = farthest(a)
    for _ in range(2):
        left = mask & (dist(a) <= dist(b))
        right = mask & ~left
        a, b = center(left), center(right)
    # Ignore tiny clusters, smooth gradients, and weakly separated motions.
    within = (dist(a) * left + dist(b) * right).sum(-1) / mask.sum(-1).clamp_min(1)
    gap2 = (a - b).square().sum(-1).squeeze(-1)
    use = ((left.sum(-1) >= 6) & (right.sum(-1) >= 6)
           & (gap2 >= 3.0 ** 2) & (gap2 >= 16.0 * within))
    return left, right, use


def flow_loss(out: Dict[str, Tensor], gt: Tensor, valid: Tensor,
              visible: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """Return total and unweighted components, all scalar tensors.

    gt [B,2,H,W], valid and visible [B,H,W] bool. visible means that a
    genuine, unoccluded in-frame correspondence exists. Use None if unknown.
    The final flow is supervised at *all* finite valid labels, including
    occluded/out-of-frame points. No labels are inferred from missing GT.

    For auxiliary supervision, H,W must be multiples of 16. q and k are the
    actual pre-attention projections, with logits (q @ k.T) / 8.
    """
    b, _, h, w = gt.shape
    good = valid.bool() & torch.isfinite(gt).all(1)
    target = gt.float().masked_fill(~good[:, None], 0.0).movedim(1, -1)
    pred = out["flow"].float().movedim(1, -1)
    main = _mean(_robust(pred - target), good)
    zero = main.new_zeros(())
    losses = dict(flow=main, visibility=zero, coarse=zero, fine=zero,
                  proposal=zero, split=zero, total=main)
    if visible is None:
        return losses
    if h % 16 or w % 16:
        raise ValueError("Auxiliary losses require H and W divisible by 16")

    y, x = torch.meshgrid(torch.arange(h, device=gt.device),
                          torch.arange(w, device=gt.device), indexing="ij")
    tx, ty = target[..., 0] + x, target[..., 1] + y
    match = good & visible.bool() & (tx >= 0) & (ty >= 0) & (tx < w) & (ty < h)
    vis = _mean(F.binary_cross_entropy_with_logits(
        out["vis_logits"][:, 0].float(), match.float(), reduction="none"), good)
    mask = _blocks(match)
    truth = _blocks(target)
    cell = (ty // 16).long() * (w // 16) + (tx // 16).long()
    ids = _blocks(cell.masked_fill(~match, 0))

    # The per-pixel NLL is exactly the visible-count-weighted cross entropy
    # of the GT destination histogram against the mean of both probabilities.
    # Gather only the 64 labels per query; no dense target histogram is needed.
    q, k = out["q"], out["k"]
    scores = (q.float() @ k.float().transpose(-2, -1)) / 8.0
    logp = scores.log_softmax(-1, dtype=torch.float32)
    hits = logp.gather(-1, ids[:, None].expand(-1, 2, -1, -1))
    coarse = _mean(math.log(2.0) - hits.logsumexp(1), mask)
    fine = _fine_nll(out,hits,ids,tx,ty,match,mask) if "mass" in out else zero

    # Expand the two /4 proposals to the pixels of their own subcell. Flow
    # values already use full-resolution units and must not be scaled by 4.
    proposals = out["proposals"].float().reshape(b, 4, h // 4, w // 4)
    proposals = F.interpolate(proposals, scale_factor=4, mode="nearest")
    proposals = _blocks(proposals.movedim(1, -1)).reshape(b, -1, 64, 2, 2)
    err = _robust(proposals - truth.unsqueeze(-2))  # [B,N,64,heads]
    proposal = _mean(err.min(-1).values, mask)

    # On confidently bimodal /8 cells only, assign distinct heads to the two
    # groups, jointly by endpoint error and match NLL. Min over permutations
    # makes the head order irrelevant. A tie selects one ordering so identical
    # heads can receive different gradients. There is no repulsion elsewhere.
    left, right, use = _two_motions(truth, mask)
    cost = err - hits.movedim(1, -1) * 0.5

    def group_cost(group):
        return ((cost * group[..., None]).sum(-2)
                / group.sum(-1, keepdim=True).clamp_min(1))

    first, second = group_cost(left), group_cost(right)
    split = _mean((first + second.flip(-1)).min(-1).values * 0.5, use)
    total = main + 0.1 * vis + 0.2 * coarse + 0.1 * fine + 0.2 * proposal + 0.1 * split
    losses.update(visibility=vis, coarse=coarse, proposal=proposal,
                  fine=fine, split=split, total=total)
    return losses
