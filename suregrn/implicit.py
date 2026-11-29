import torch

def kernel_mv(u,c,v):
    return u @ (c * (u.T @ v))


def normalize_factors(raw,c,bound):
    certificate_raw=raw.square().sum()*c.abs().max()
    scale=torch.sqrt(torch.clamp(certificate_raw/(bound*(1-1e-7)),min=1.0))
    u=raw/scale
    return u,c,scale,u.square().sum()*c.abs().max()


def optimality(q,z,u,c,mask,kappa):
    p=q.sigmoid()
    return q-z-kernel_mv(u,c,p)-kappa*mask*(1-p)


def solve_equilibrium(z,u,c,mask,kappa,tol,maxiter,damping):
    q=z.clone()
    for iteration in range(1,maxiter+1):
        p=q.sigmoid()
        q=(1-damping)*q+damping*(z+kernel_mv(u,c,p)+kappa*mask*(1-p))
        residual=optimality(q,z,u,c,mask,kappa).abs().max()
        if float(residual)<=tol:
            return q,iteration,residual
    raise RuntimeError(f'Global equilibrium did not converge: iterations={maxiter}, residual={float(residual)}')


class ImplicitLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,u,c,mask,kappa,tol,maxiter,damping):
        q,iteration,residual=solve_equilibrium(z,u,c,mask,kappa,tol,maxiter,damping)
        p=q.sigmoid()
        ctx.save_for_backward(p,u,c,mask,kappa)
        diag=z.new_tensor([iteration,float(residual)])
        ctx.mark_non_differentiable(diag)
        return q,diag

    @staticmethod
    def backward(ctx,grad_q,grad_diag):
        p,u,c,mask,kappa=ctx.saved_tensors
        s=p*(1-p)
        d0=1/(1+kappa*mask*s)
        # Invert J_q^T = I + kappa M S - S K; equivalent to H^{-1}
        # but avoids division by p(1-p) for extreme logits.
        left=(s*d0)[:,None]*u*c[None,:]
        small=torch.eye(c.numel(),dtype=u.dtype,device=u.device)-u.T@left
        adjoint=d0*grad_q+left@torch.linalg.solve(small,u.T@(d0*grad_q))
        up=u.T@p;ua=u.T@adjoint
        grad_u=adjoint[:,None]*(c*up)[None,:]+p[:,None]*(c*ua)[None,:]
        return adjoint,grad_u,ua*up,None,(adjoint*mask*(1-p)).sum().reshape_as(kappa),None,None,None


def implicit_solve(z,u,c,mask,kappa,tol=1e-8,maxiter=100,damping=1.):
    return ImplicitLogits.apply(z,u,c,mask,kappa,tol,maxiter,damping)


@torch.no_grad()
def spectral_diagnostics(u,c):
    gram=u.T@u
    values,vectors=torch.linalg.eigh((gram+gram.T)/2)
    root=(vectors*values.clamp_min(0).sqrt()[None,:])@vectors.T
    small=(root*c[None,:])@root
    norm=torch.linalg.eigvalsh((small+small.T)/2).abs().max()
    return {'certified_bound':float(u.square().sum()*c.abs().max()),'actual_low_rank_spectral_norm':float(norm)}
