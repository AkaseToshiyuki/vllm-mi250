# SPDX-License-Identifier: Apache-2.0
"""gfx90a mHC, GLM shape 4 streams x 4096. Projection accumulates in FP32."""
import torch
import triton
import triton.language as tl

@triton.jit
def _post(X,R,P,C,Y,H:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0)
    d=tl.program_id(1)*B+tl.arange(0,B)
    x=tl.load(X+t*H+d).to(tl.float32)
    r0=tl.load(R+(t*4+0)*H+d).to(tl.float32)
    r1=tl.load(R+(t*4+1)*H+d).to(tl.float32)
    r2=tl.load(R+(t*4+2)*H+d).to(tl.float32)
    r3=tl.load(R+(t*4+3)*H+d).to(tl.float32)
    for j in tl.static_range(4):
        v=r0*tl.load(C+t*16+j)+r1*tl.load(C+t*16+4+j)
        v=v+r2*tl.load(C+t*16+8+j)+r3*tl.load(C+t*16+12+j)
        tl.store(Y+(t*4+j)*H+d,v+x*tl.load(P+t*4+j))

@triton.jit
def _project(R,F,A, H:tl.constexpr, BK:tl.constexpr, NK:tl.constexpr):
    t=tl.program_id(0)
    m=tl.program_id(1)*4+tl.arange(0,4)
    k=tl.program_id(2)*BK+tl.arange(0,BK)
    x=tl.load(R+t*(4*H)+k).to(tl.float32)
    w=tl.load(F+m[:,None]*(4*H)+k[None,:])
    z=tl.sum(w*x[None,:],1)
    tl.store(A+(t*25+m)*NK+tl.program_id(2),z)
    if tl.program_id(1)==0:
        tl.store(A+(t*25+24)*NK+tl.program_id(2),tl.sum(x*x,0))

@triton.jit
def _gate(A,S,B,P,C,Pre, H:tl.constexpr,NK:tl.constexpr,RMS:tl.constexpr,PRE:tl.constexpr,
          EPS:tl.constexpr,PM:tl.constexpr,NIT:tl.constexpr):
    t=tl.program_id(0)
    k=tl.arange(0,NK)
    d=tl.arange(0,4)
    inv=tl.rsqrt(tl.sum(tl.load(A+(t*25+24)*NK+k),0)/(4*H)+RMS)
    pr=tl.sum(tl.load(A+(t*25+d[:,None])*NK+k[None,:]),1)*inv
    po=tl.sum(tl.load(A+(t*25+4+d[:,None])*NK+k[None,:]),1)*inv
    tl.store(Pre+t*4+d,tl.sigmoid(pr*tl.load(S)+tl.load(B+d))+PRE)
    tl.store(P+t*4+d,tl.sigmoid(po*tl.load(S+1)+tl.load(B+4+d))*PM)
    i=tl.arange(0,16)
    mat=tl.sum(tl.load(A+(t*25+8+i[:,None])*NK+k[None,:]),1)*inv
    mat=tl.reshape(mat*tl.load(S+2)+tl.load(B+8+i),(4,4))
    mat=tl.exp(mat-tl.max(mat,1)[:,None])
    mat=mat/tl.sum(mat,1)[:,None]+EPS
    mat=mat/(tl.sum(mat,0)[None,:]+EPS)
    for _ in range(NIT-1):
        mat=mat/(tl.sum(mat,1)[:,None]+EPS)
        mat=mat/(tl.sum(mat,0)[None,:]+EPS)
    tl.store(C+t*16+i,tl.reshape(mat,(16,)))

@triton.jit
def _gate_mix(R,A,S,B,P,C,Y, H:tl.constexpr,NK:tl.constexpr,RMS:tl.constexpr,PRE:tl.constexpr,
          EPS:tl.constexpr,PM:tl.constexpr,NIT:tl.constexpr,TILE:tl.constexpr):
    t=tl.program_id(0)
    k=tl.arange(0,NK)
    d=tl.arange(0,4)
    inv=tl.rsqrt(tl.sum(tl.load(A+(t*25+24)*NK+k),0)/(4*H)+RMS)
    pr=tl.sum(tl.load(A+(t*25+d[:,None])*NK+k[None,:]),1)*inv
    tile=tl.program_id(1)
    if tile < H//TILE:
        coeff=tl.sigmoid(pr*tl.load(S)+tl.load(B+d))+PRE
        col=tile*TILE+tl.arange(0,TILE)
        residual=tl.load(R+(t*4+d[:,None])*H+col[None,:]).to(tl.float32)
        tl.store(Y+t*H+col,tl.sum(residual*coeff[:,None],0))
    else:
        po=tl.sum(tl.load(A+(t*25+4+d[:,None])*NK+k[None,:]),1)*inv
        tl.store(P+t*4+d,tl.sigmoid(po*tl.load(S+1)+tl.load(B+4+d))*PM)
        i=tl.arange(0,16)
        mat=tl.sum(tl.load(A+(t*25+8+i[:,None])*NK+k[None,:]),1)*inv
        mat=tl.reshape(mat*tl.load(S+2)+tl.load(B+8+i),(4,4))
        mat=tl.exp(mat-tl.max(mat,1)[:,None])
        mat=mat/tl.sum(mat,1)[:,None]+EPS
        mat=mat/(tl.sum(mat,0)[None,:]+EPS)
        for _ in range(NIT-1):
            mat=mat/(tl.sum(mat,1)[:,None]+EPS)
            mat=mat/(tl.sum(mat,0)[None,:]+EPS)
        tl.store(C+t*16+i,tl.reshape(mat,(16,)))

@triton.jit
def _mix(R,Pre,Y,H:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0)
    d=tl.program_id(1)*B+tl.arange(0,B)
    i=tl.arange(0,4)
    x=tl.load(R+(t*4+i[:,None])*H+d[None,:]).to(tl.float32)
    pre=tl.load(Pre+t*4+i)
    tl.store(Y+t*H+d,tl.sum(x*pre[:,None],0))

def post(x,r,p,c):
    shape=r.shape
    t=r.numel()//16384
    y=torch.empty_like(r,memory_format=torch.contiguous_format)
    _post[(t,16)](x,r,p,c,y,4096,256,num_warps=4)
    return y

def _small_pre(r,f,s,b,rms,eps_pre,eps,pm,repeat):
    t=r.numel()//16384
    dev=r.device
    a=torch.empty((t,25,64),device=dev,dtype=torch.float32)
    _project[(t,6,64)](r,f,a,4096,256,64,num_warps=4)
    p=torch.empty((t,4,1),device=dev,dtype=torch.float32)
    c=torch.empty((t,4,4),device=dev,dtype=torch.float32)
    y=torch.empty((t,4096),device=dev,dtype=r.dtype)
    _gate_mix[(t,17)](r,a,s,b,p,c,y,4096,64,rms,eps_pre,eps,pm,repeat,256,num_warps=4)
    return p,c,y
def pre(r,f,s,b,rms,eps_pre,eps,pm,repeat):
    t=r.numel()//16384
    if 1 <= t <= 8:
        return _small_pre(r,f,s,b,rms,eps_pre,eps,pm,repeat)
    dev=r.device
    a=torch.empty((t,25,64),device=dev,dtype=torch.float32)
    _project[(t,6,64)](r,f,a,4096,256,64,num_warps=4)
    p=torch.empty((t,4,1),device=dev,dtype=torch.float32)
    c=torch.empty((t,4,4),device=dev,dtype=torch.float32)
    pr=torch.empty((t,4),device=dev,dtype=torch.float32)
    y=torch.empty((t,4096),device=dev,dtype=r.dtype)
    _gate[(t,)](a,s,b,p,c,pr,4096,64,rms,eps_pre,eps,pm,repeat,num_warps=4)
    _mix[(t,16)](r,pr,y,4096,256,num_warps=4)
    return p,c,y
