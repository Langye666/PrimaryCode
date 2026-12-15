"""A research prototype, not trained weights or a custom fused kernel.

Both entry points take BHWC features on a stride-16 grid (no special tokens).
The source is frame 0. The returned flow is in input pixels, channel order (dx,dy).
Use a fixed size divisible by 128. No image or early encoder feature is needed.
"""
import torch
from torch import nn
from torch.nn import functional as F


def split_cells(x, factor):
    """[B,H,W,factor**2*C] -> [B,H*factor,W*factor,C], row-major."""
    b, h, w, _ = x.shape
    return (x.reshape(b, h, w, factor, factor, -1)
            .permute(0, 1, 3, 2, 4, 5).reshape(b, h*factor, w*factor, -1))


def pack_cells(x, factor):
    """[B,H,W,C] -> [B,H/factor,W/factor,factor**2,C], row-major."""
    b, h, w, c = x.shape
    return (x.reshape(b, h//factor, factor, w//factor, factor, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, h//factor, w//factor, factor**2, c))


def local_position(width):
    """Fixed 2D sinusoidal positions reset per 8x8 window."""
    v = torch.arange(8, dtype=torch.float32)
    y, x = torch.meshgrid(v, v, indexing="ij")
    omega = 10000.0 ** (-torch.arange(width//4) / (width//4))
    t = torch.stack([x, y], -1).reshape(64, 2, 1) * omega
    return torch.cat([torch.sin(t), torch.cos(t)], -1).reshape(1, 64, width)


class Block(nn.Module):
    """Pre-norm ViT. Cross mode reads both streams before updating either."""
    def __init__(self, dim, cross=False):
        super().__init__()
        self.cross, self.dim, self.heads = cross, dim, dim//64
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2*dim),
                                 nn.GELU(), nn.Linear(2*dim, dim))
        if not cross:
            self.register_buffer("pos", local_position(dim), persistent=False)

    def forward(self, x):
        b, h, w, c = x.shape
        if self.cross:
            # Batch layout [all source frames, all target frames].
            z = x.reshape(b, h*w, c)
            q_in = self.norm(z)
        else:
            z = pack_cells(x, 8).reshape(-1, 64, c)
            q_in = self.norm(z) + self.pos.to(z.dtype)
        q, k, v = (self.qkv(q_in).reshape(z.shape[0], z.shape[1], 3, self.heads, 64)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        if self.cross:
            # Fixed swap. A backend can bind the opposite frame as K/V.
            k = torch.cat((k[b//2:], k[:b//2]), 0)
            v = torch.cat((v[b//2:], v[:b//2]), 0)
        a = F.scaled_dot_product_attention(q, k, v)
        z = z + self.proj(a.transpose(1, 2).reshape_as(z))
        z = z + self.ffn(z)
        if self.cross:
            return z.reshape(b, h, w, c)
        return split_cells(z.reshape(b, h//8, w//8, 64*c), 8)


def position_tables(size):
    """Target and source /4 cell centers in a shared coordinate system."""
    p = (torch.arange(size//4, dtype=torch.float32) + 0.5) * (8.0 / size) - 1.0
    y, x = torch.meshgrid(p, p, indexing="ij")
    phi = torch.stack((torch.ones_like(x), x, y, x*x+y*y), -1)[None]
    target = pack_cells(phi, 4).reshape(1, (size//16)**2, 16, 4)
    source = pack_cells(phi[..., 1:3], 2).reshape(1, 1, (size//8)**2, 4, 2)
    return target, source


def transport(q, k, a, b, phi):
    """Return the four *unnormalized* moments for each subcell.

    q,k: [B,2,M,64], [B,2,N,64]. a,b: [B,M,4,16], [B,N,16,16].
    phi: [1,N,16,4]. For each (head,i,r), computes the sum over (j,s)
    of softmax(q k^T / 8)[i,j] * dot(a[i,r],b[j,s]) * phi[j,s].
    Subcells never form an all-pairs matrix. Tests also cover float64.
    """
    v = (b.transpose(-1, -2) @ phi).flatten(-2)             # [B,N,64]
    v = v[:, None].expand(-1, q.shape[1], -1, -1)
    mixed = F.scaled_dot_product_attention(q, k, v)
    return a[:, None] @ mixed.unflatten(-1, (16, 4))       # [B,2,M,4,4]


class MomentReadout(nn.Module):
    """Replace the final predictor. For a CroCo-like decoder, use its last
    source state and the target memory already used by the last cross block.
    """
    def __init__(self, src_dim=384, tgt_dim=384, size=512):
        super().__init__()
        if size < 128 or size % 128:
            raise ValueError("size must be a positive multiple of 128")
        self.size = size
        self.src_norm = nn.LayerNorm(src_dim)
        self.tgt_norm = nn.LayerNorm(tgt_dim)
        self.q_proj = nn.Linear(src_dim, 4*2*64)
        self.k_proj = nn.Linear(tgt_dim, 2*64)
        self.a_proj = nn.Linear(src_dim, 16*16)
        self.b_proj = nn.Linear(tgt_dim, 16*16)
        self.fuse = nn.Linear(128 + 64 + 32, 128)
        self.refine = Block(128)
        # Each /4 cell has 2 context coordinates and 16 x (mode, visibility, dx, dy).
        self.decode = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 4*(2+16*4)))
        phi, center = position_tables(size)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("center", center, persistent=False)

    def forward(self, src, tgt, return_aux=False, detach_gate=False):
        B, h, w, _ = src.shape
        if (h, w) != (self.size//16, self.size//16) or tgt.shape[:3] != src.shape[:3]:
            raise ValueError("Expected two BHWC feature grids with stride 16")
        s, t = self.src_norm(src), self.tgt_norm(tgt)
        M, N = 4*h*w, h*w
        qmap = split_cells(self.q_proj(s), 2)
        q = qmap.reshape(B, M, 2, 64).transpose(1, 2)
        k = self.k_proj(t).reshape(B, N, 2, 64).transpose(1, 2)
        # Each detail code lives on the positive simplex. Temperature is a
        # hyperparameter. Very diffuse codes regress toward the patch center.
        a = pack_cells(split_cells(self.a_proj(s), 4), 2).reshape(B, M, 4, 16)
        b = self.b_proj(t).reshape(B, N, 16, 16)
        a = F.softmax(a * 2.0, dim=-1)
        b = F.softmax(b * 2.0, dim=-1)
        raw = transport(q, k, a, b, self.phi.to(b.dtype))
        # Keep the division and subtraction in FP32. The data path above uses
        # the model dtype. This reference does not enforce the device's accumulator.
        raw = raw.float()
        mass = raw[..., :1]
        stats = raw[..., 1:] / mass.clamp_min(1e-6)
        xy = stats[..., :2]
        spread = (stats[..., 2:] - (xy*xy).sum(-1, keepdim=True)).clamp_min(0)
        delta = xy - self.center.float()                    # normalized displacement
        evidence = torch.cat([delta, spread, mass], -1).transpose(1, 2)
        fused = torch.cat((qmap, a.reshape(B, 2*h, 2*w, 64),
                           evidence.reshape(B, 2*h, 2*w, 32).to(q.dtype)), -1)
        z = self.refine(self.fuse(fused))
        c = split_cells(self.decode(z), 2).float()         # /4 grid
        context = c[..., :2] * (self.size/16.0)
        pix = c[..., 2:].reshape(B, 4*h, 4*w, 16, 4)
        mode, vis = pix[..., :1].sigmoid(), pix[..., 1:2]
        residual = pix[..., 2:] * 2.0
        props = split_cells(delta.reshape(2*B, 2*h, 2*w, 8), 2)
        props = props.reshape(B, 2, 4*h, 4*w, 2) * (self.size/2.0)
        p0, p1 = props.unbind(1)
        matched = p0.unsqueeze(-2) + mode * (p1-p0).unsqueeze(-2)
        ctx = context.unsqueeze(-2)
        # With visibility labels, the endpoint loss can learn to lower
        # visibility instead of improving matches. Optionally block this
        # gradient while keeping the BCE path through vis_logits intact.
        gate = vis.sigmoid()
        if self.training and detach_gate:
            gate = gate.detach()
        final = ctx + gate * (matched-ctx) + residual
        flow = split_cells(final.flatten(-2), 4).permute(0, 3, 1, 2)
        if not return_aux:
            return flow
        return dict(flow=flow, vis_logits=split_cells(vis.flatten(-2), 4).permute(0,3,1,2),
                    proposals=props.permute(0, 1, 4, 2, 3), q=q, k=k,
                    source_codes=a, target_codes=b, mass=mass.squeeze(-1))


class FullFlowHead(nn.Module):
    """Standalone alternative. Input is the final token grid of each frame.
    L-X-L-X denotes two local and two bidirectional cross-attention blocks.
    Both directions use the same weights in a block. No weights tied across depth.
    Set lite=True to run L-X-L, a 13.74G comparison with the 14G baseline.
    """
    def __init__(self, src_dim=384, tgt_dim=384, size=512, lite=False):
        super().__init__()
        self.src = nn.Linear(src_dim, 256)
        self.tgt = self.src if src_dim == tgt_dim else nn.Linear(tgt_dim, 256)
        blocks = [Block(256), Block(256, True), Block(256)]
        if not lite:
            blocks.append(Block(256, True))
        self.trunk = nn.Sequential(*blocks)
        self.readout = MomentReadout(256, 256, size)

    def forward(self, src, tgt, return_aux=False, detach_gate=False):
        z = torch.cat([self.src(src), self.tgt(tgt)], 0)
        s, t = self.trunk(z).chunk(2, 0)
        return self.readout(s, t, return_aux=return_aux, detach_gate=detach_gate)
