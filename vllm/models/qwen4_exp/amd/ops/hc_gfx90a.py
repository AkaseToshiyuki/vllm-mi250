"""Small-batch BF16 hyperconnection projection and gate for MI250."""
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _hc_projection_mix(X, L, W, Y, SX: tl.constexpr, SL: tl.constexpr,
                       N: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                       B: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, BK)
    rows = tl.arange(0, triton.next_power_of_2(N))
    q = tl.load(L + rows[:, None] * SL + k[None, :],
                mask=(rows[:, None] < N) & (k[None, :] < K), other=0.0).to(tl.float32) * 0.25
    q = (q * tl.sigmoid(q)).to(tl.bfloat16).to(tl.float32)
    acc = tl.full((triton.next_power_of_2(N), B), 0., tl.float32)
    for branch in tl.static_range(4):
        col = branch * H + h
        w = tl.load(W + col[:, None] * K + k[None, :],
                    mask=(h[:, None] < H) & (k[None, :] < K), other=0.0).to(tl.float32)
        g = tl.sum(q[:, None, :] * w[None, :, :], axis=2).to(tl.bfloat16).to(tl.float32)
        x = tl.load(X + rows[:, None] * SX + col[None, :],
                    mask=(rows[:, None] < N) & (h[None, :] < H), other=0.0)
        acc += x.to(tl.float32) * tl.sigmoid(g)
    tl.store(Y + rows[:, None] * H + h[None, :], acc * 0.25,
             mask=(rows[:, None] < N) & (h[None, :] < H))

def projection_mix(x, low, weight, block=4, warps=4):
    n = x.shape[0]
    h = x.shape[1] // 4
    out = x.new_empty((n,h))
    _hc_projection_mix[(triton.cdiv(h,block),)](
        x,low,weight,out,x.stride(0),low.stride(0),n,h,low.shape[1],block,
        triton.next_power_of_2(low.shape[1]),num_warps=warps,num_stages=1)
    return out

@triton.jit
def _hc_mfma(X,L,W,Y,SX:tl.constexpr,SL:tl.constexpr,N:tl.constexpr,
             B:tl.constexpr,BK:tl.constexpr):
    r = tl.arange(0,16)
    c = tl.arange(0,4*B)
    h = tl.program_id(0)*B + c%B
    oc = (c//B)*2560 + h
    acc = tl.full((16,4*B),0,tl.float32)
    for chunk in tl.static_range(triton.cdiv(320,BK)):
        k = chunk*BK+tl.arange(0,BK)
        low=tl.load(L+r[:,None]*SL+k[None,:],mask=(r[:,None]<N)&(k[None,:]<320),other=0.).to(tl.float32)*0.25
        w=tl.load(W+oc[:,None]*320+k[None,:],mask=k[None,:]<320,other=0.)
        acc=tl.dot((low*tl.sigmoid(low)).to(tl.bfloat16),tl.trans(w),acc)
    gate=tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
    x=tl.load(X+r[:,None]*SX+oc[None,:],mask=r[:,None]<N,other=0.).to(tl.float32)
    mixed=tl.sum((gate*x).reshape(16,4,B),axis=1)*0.25
    tl.store(Y+r[:,None]*2560+tl.program_id(0)*B+tl.arange(0,B)[None,:],mixed,mask=r[:,None]<N)

def mfma_mix(x,low,w,b,bk,warps):
    y=x.new_empty((x.shape[0],2560))
    _hc_mfma[(2560//b,)](x,low,w,y,x.stride(0),low.stride(0),x.shape[0],b,bk,num_warps=warps,num_stages=1)
    return y
