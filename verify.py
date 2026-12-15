"""CPU checks for the research head. Execute with python verify.py.
No datasets, network or pretrained checkpoints needed.
"""
import argparse
import math
import torch
import torch.nn.functional as F
from flow_head import (FullFlowHead, MomentReadout, pack_cells, split_cells,
                       transport, position_tables)
from budget import estimate
from train_loss import flow_loss


def check_identity():
    data = torch.arange(2*16*24*5).reshape(2, 16, 24, 5)
    for f in (2,4,8):
        torch.testing.assert_close(split_cells(pack_cells(data, f).flatten(-2), f), data)
    # Compare output AND first-order gradients with the fully expanded kernel.
    def variable(*shape):
        return torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    q, k = variable(2,2,5,64), variable(2,2,7,64)
    a0, b0 = variable(2,5,4,16), variable(2,7,16,16)
    a, b = a0.softmax(-1), b0.softmax(-1)
    phi = position_tables(128)[0][:, :7].double()
    compact = transport(q,k,a,b,phi)
    coarse = (q @ k.transpose(-1, -2)/8).softmax(-1)
    affinity = torch.einsum('bird,bjsd->birjs', a, b)
    weights = coarse[:, :, :, None, :, None] * affinity[:, None]
    direct = torch.einsum('bhirjs,jsc->bhirc', weights, phi[0])
    torch.testing.assert_close(compact, direct, atol=1e-11, rtol=1e-11)
    probe = torch.randn_like(compact)
    def grad(x):
        return torch.autograd.grad((x*probe).sum(), (q,k,a0,b0), retain_graph=True)
    g1, g2 = grad(compact), grad(direct)
    for u,v in zip(g1,g2):
        torch.testing.assert_close(u,v,atol=1e-11,rtol=1e-11)
    print("kernel vs explicit FP64, max abs %.3g, max gradient difference %.3g" %
          ((compact-direct).abs().max(), max((u-v).abs().max() for u,v in zip(g1,g2))))


@torch.no_grad()
def collision():
    # Stress test only: different target patches use IDENTICAL within-patch
    # phase codes. Ideal source codes and a perfect gate are supplied by hand.
    # Source is the bottom right /8 group in the top left /16 patch.
    phi, center = position_tables(512)
    src = center[0,0,65]
    basis = torch.eye(16)
    b = basis[None,None].repeat(1,2,1,1)
    def case(name, ids, offsets, motions):
        a = basis[offsets][None,None]
        k = torch.zeros(1,2,2,64)
        q = torch.zeros(1,2,1,64)
        k[0,0,0,0] = k[0,1,1,0] = 8.
        def result(strength):
            q[...,0] = strength
            m = transport(q,k,a,b,phi[:,ids])[0,:,0]
            return (m[...,1:3] / m[...,:1] - src) * 256
        target = torch.tensor(motions,dtype=torch.float32)
        single = (result(0)[0] - target).norm(dim=-1).mean()
        oracle = (result(80) - target[None]).norm(dim=-1).min(0).values.mean()
        print("%s, shared equal mixture %.4f px, two pure heads + oracle gate %.4f px" %
              (name, single, oracle))
        return float(single),float(oracle)
    # Two equally weighted destinations match an /8 group translated by 4 px.
    assert case("cross-patch +4", [0,1], [11,8,15,12], [[4,0]]*4) == (8.,0.)
    # The left and right columns move by 0 and 128 pixels respectively.
    assert case("two motions", [0,8], [10,11,14,15], [[0,0],[128,0]]*2) == (64.,0.)


@torch.no_grad()
def check_fine_loss():
    # Explicit 32 x 32 toy image. Recompute GT hits with independent XY indices.
    B, H, W = 2, 32, 32
    q,k = torch.randn(B,2,16,64), torch.randn(B,2,4,64)
    a = torch.randn(B,16,4,16).softmax(-1)
    b = torch.randn(B,4,16,16).softmax(-1)
    phi = position_tables(32)[0]
    mass = transport(q,k,a,b,phi)[...,0]
    gt = torch.randint(-6,7,(B,2,H,W)).float()
    visible = torch.rand(B,H,W) > 0.1
    out = dict(q=q,k=k,mass=mass,source_codes=a,target_codes=b,flow=gt,
               vis_logits=torch.zeros(B,1,H,W),proposals=torch.zeros(B,2,2,8,8))
    measured = flow_loss(out,gt,torch.ones_like(visible),visible)['fine']
    coarse = (q @ k.transpose(-1,-2)/8).softmax(-1)
    joint = torch.einsum('bhij,bird,bjsd->bhirjs',coarse,a,b)
    prob = (joint/joint.sum((-1,-2),keepdim=True)).mean(1)
    y,x = torch.meshgrid(torch.arange(H),torch.arange(W),indexing='ij')
    ty,tx = y + gt[:,1].long(), x + gt[:,0].long()
    take = visible & (ty>=0) & (tx>=0) & (ty<H) & (tx<W)
    batch,v,u = take.nonzero(as_tuple=True)
    i,r = (v//8)*4 + u//8, ((v//4)%2)*2 + (u//4)%2
    t,s = ty[take],tx[take]
    j,l = (t//16)*2 + s//16, ((t//4)%4)*4 + (s//4)%4
    expected = -prob[batch,i,r,j,l].log().mean()
    torch.testing.assert_close(measured, expected, atol=2e-6, rtol=1e-6)
    print("fine supervision vs explicit kernel NLL, abs error %.3g" % abs(measured-expected))


@torch.no_grad()
def export_check(model,src,tgt):
    program = torch.export.export(model,(src,tgt))
    names = {str(n.target) for n in program.graph.nodes if n.op=='call_function'}
    forbidden = ('grid_sampler','grid_sample','topk','gather','scatter','deform_conv')
    assert not any(word in name for name in names for word in forbidden)
    torch.testing.assert_close(program.module()(src,tgt),model(src,tgt))
    print("  static export agrees with eager, no dynamic sampler, topk, gather or scatter")


@torch.no_grad()
def count_matrices(model, src, tgt):
    """Instrument actual linear, SDPA, and batched matmul dimensions."""
    totals = dict(linear=0,sdpa=0,matmul=0)
    def linear(mod, inputs, out):
        totals['linear'] += 2*out.numel()*mod.in_features
    hooks = [m.register_forward_hook(linear) for m in model.modules()
             if isinstance(m, torch.nn.Linear)]
    original, matmul = F.scaled_dot_product_attention, torch.Tensor.__matmul__
    def count_sdpa(q,k,v,*args,**kw):
        totals['sdpa'] += 2*math.prod(q.shape[:-1])*k.size(-2)*(k.size(-1)+v.size(-1))
        return original(q,k,v,*args,**kw)
    def count_matmul(a,b):
        y = matmul(a,b)
        totals['matmul'] += 2*y.numel()*a.shape[-1]
        return y
    try:
        F.scaled_dot_product_attention = count_sdpa
        torch.Tensor.__matmul__ = count_matmul
        out = model(src,tgt)
        assert out.shape == (1,2,512,512)
        assert torch.isfinite(out).all()
    finally:
        for h in hooks:
            h.remove()
        F.scaled_dot_product_attention = original
        torch.Tensor.__matmul__ = matmul
    return sum(totals.values())


def gate_probe(detach):
    """Intentional overfit to just TWO synthetic feature pairs, no real images.
    Compare the visibility BCE and endpoint loss with a shared random seed.
    """
    torch.manual_seed(17)
    model = MomentReadout(size=128).train()
    src = torch.randn(2,8,8,384)
    tgt = torch.stack([torch.roll(src[0],1,dims=1),torch.roll(src[1],-1,dims=0)])
    gt = torch.zeros(2,2,128,128)
    gt[0,0] = 16
    gt[1,1] = -16
    valid = torch.ones(2,128,128,dtype=torch.bool)
    visible = valid.clone()
    visible[0,:,-16:] = False
    visible[1,:16,:] = False
    optim = torch.optim.AdamW(model.parameters(),lr=1e-3)
    for i in range(61):
        optim.zero_grad(set_to_none=True)
        pred = model(src,tgt,return_aux=True,detach_gate=detach)
        loss = flow_loss(pred,gt,valid,visible)
        if i in (0,30,60):
            print("  detach_gate=%s, updates=%02d, flow loss %.3f, visibility BCE %.3f" %
                  (detach,i,loss["flow"].item(),loss["visibility"].item()))
        if i < 60:
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()


def run(export=False, smoke=False):
    torch.manual_seed(29)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    check_identity()
    collision()
    check_fine_loss()
    src, tgt = torch.randn(2,1,32,32,384)
    budget = estimate()
    for net,key in [(MomentReadout,'readout'), (FullFlowHead,'lite_head'),
                    (FullFlowHead,'full_head')]:
        options = dict(lite=True) if key == 'lite_head' else {}
        model = net(**options).eval()
        actual = count_matrices(model, src, tgt)
        expected = sum(budget[key+'_flops'].values())
        assert expected == actual, (expected,actual)
        print("%s, 512x512, params %d, %.9f GFLOPs (matrix only)" %
              (key,sum(p.numel() for p in model.parameters()),actual/1e9))
        if export:
            export_check(model,src,tgt)
        # Non-square channel pairing and a heterogeneous batch at smaller size.
        model = net(256,384,size=128,**options).train()
        pred = model(torch.randn(2,8,8,256),torch.randn(2,8,8,384),return_aux=True)
        gt = torch.zeros(2,2,128,128)
        gt[0,0,:,4::8] = float('nan')
        gt[0,0].reshape(128,16,8)[:,:,:4] = 16.
        valid = torch.ones(2,128,128,dtype=torch.bool)
        visible = valid.clone()
        visible[1] = False
        loss = flow_loss(pred,gt,valid,visible)
        assert loss['split'] > 0 and torch.isfinite(loss['total'])
        assert flow_loss(pred,gt,~valid,visible)['total'] == 0
        loss['total'].backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        print("  mixed-label backward OK")
    if smoke:
        print("Toy overfit on two 128x128 artificial token pairs")
        torch.set_num_threads(min(3,torch.get_num_threads()))
        gate_probe(False)
        gate_probe(True)
    print("All checks passed. These checks do not measure real optical-flow accuracy.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="also check torch.export (tested on 2.4.1)")
    parser.add_argument("--smoke", action="store_true", help="also run two short synthetic training runs")
    run(**vars(parser.parse_args()))
