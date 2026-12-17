"""MI250 decode-only BF16 projection. Preserve ATen's FP32 accumulation tree."""
import ctypes as C
from pathlib import Path
import torch

_op = C.CDLL(str(Path(__file__).with_name("liblinear48.so"))).bfop
_op.argtypes = [C.c_void_p]*4+[C.c_uint]*7+[C.c_void_p]
_op.restype = C.c_int
_large = C.CDLL(str(Path(__file__).with_name("liblarge56.so")))
_wide = _large.large56
_wide.argtypes = _op.argtypes
_wide.restype = C.c_int
_encode = _large.encode55
_encode.argtypes = [C.c_void_p]*3+[C.c_uint]*2
_encode.restype = C.c_int
_rules = {}
# (N, K) -> rows -> (K start mask, row period, code, waves per block)
def _use(n, k, rows, code, waves=1, mask=0, step=16):
    for m in rows:
        _rules.setdefault((n,k), {})[m] = (mask, step, code, waves)
_short = (4,5,6,7,8,9,10,12,14,16)
_use(5120,288,_short,1,4)
_use(5120,288,[24,32],7,2)
_use(5120,288,[72],5,4,1)
_use(5120,288,[96],5,2,1,48)
_use(1792,5120,_short,9)
_use(1792,5120,[24,32],7,1,3)
_use(576,5120,_short,13)
_use(576,5120,[24,32],7,1,3)
_use(576,5120,[96],7,1,3,32)
# Codes >= 100 dispatch the 12-bit lossless weight reader or LDS-shared tiles.
_use(4096,1280,_short,101)
_use(5120,1024,_short,101)
_use(1792,5120,[40,48],122,0,3,16)
_use(1792,5120,[56,64,72,80,84,96],122,0,3,32)
_use(4096,1280,[24,32,56,64],122)
_use(4096,1280,[40,48],122,1,3,16)
_use(4096,1280,[72,80,84,96,128],121,1,3,32)
_use(5120,1024,[24,32],122)
_use(5120,1024,[40,48],121)
_use(5120,1024,[72,80,84,96],121,1,3,32)
_cal = {}

def pack(w):
    n,k=w.shape
    q=k//64*64
    a=w[:,:q].reshape(n//16,16,q//32,4,8).permute(0,2,3,1,4).reshape(n//16,-1)
    if k==q:
        return a.contiguous().reshape(n,k)
    tail=w[:,q:].reshape(n//16,16,2,4,4).permute(0,2,3,1,4).reshape(n//16,-1)
    return torch.cat((a,tail),dim=1).reshape(n,k)

def _call(x,pw,dst,stream,cfg,phase=None):
    if cfg[2]>=100:
        rc=_wide(stream.cuda_stream,x.data_ptr(),pw.data_ptr(),dst,
                 x.shape[0],pw.shape[0],x.shape[1],cfg[0],cfg[1],cfg[2]-100,cfg[3],phase)
    else:
        rc = _op(stream.cuda_stream,x.data_ptr(),pw.data_ptr(),dst,
                 x.shape[0],pw.shape[0],pw.shape[1],*cfg,phase)
    if rc:
        raise RuntimeError("gfx90a linear projection failed",rc)

def _calibrate(w, pw):
    # Private generator, no mutation of user weights or model RNG.
    n,k=w.shape
    stream=torch.cuda.current_stream(w.device)
    gen=torch.Generator(device=w.device).manual_seed(424348)
    checks={}
    for m,cfg in _rules[n,k].items():
        checks[m]=[]
        y=w.new_empty(m,n)
        for scale in (1.,.015625,8.,.5):
            x=torch.randn((m,k),dtype=w.dtype,device=w.device,generator=gen).mul_(scale)
            ref=torch.nn.functional.linear(x,w)
            _call(x,pw,y.data_ptr(),stream,cfg)
            checks[m].append((y.view(torch.int16)==ref.view(torch.int16)).all())
    ok=torch.stack([torch.stack(v).all() for v in checks.values()]).tolist()
    result={m:_rules[n,k][m] for m,ready in zip(checks,ok) if ready}
    print(f"MI250 projection validated {n} {k} {sorted(result)}",flush=True)
    return result

@torch.no_grad()
def prepare(layer):
    w=layer.weight
    if (w.dtype!=torch.bfloat16 or not w.is_cuda or tuple(w.shape) not in _rules
            or not w.is_contiguous() or w.data_ptr()%16 or not torch.version.hip
            or not torch.cuda.get_device_properties(w.device).gcnArchName.startswith("gfx90a")):
        return
    key=(w.device,*w.shape)
    if hasattr(layer,"_mi250_plan"):
        delattr(layer,"_mi250_plan")
    pw=pack(w.detach())
    if w.shape in ((4096,1280),(5120,1024)):
        # Validate *every* matrix before omitting any bits. This is not a
        # quantizer. Out-of-domain weights use the native BF16 fallback.
        if bool((pw.view(torch.int16)&15).any()):
            return
        v=pw.new_empty((pw.shape[0],3*pw.shape[1]//8),dtype=torch.int32)
        rc=_encode(torch.cuda.current_stream(w.device).cuda_stream,
                   pw.data_ptr(),v.data_ptr(),pw.numel()//8,0)
        if rc:raise RuntimeError("lossless BF16 packing",rc)
        pw=v
    if key not in _cal:
        _cal[key]=_calibrate(w,pw)
    if _cal[key]:
        layer._mi250_plan=(w.data_ptr(),pw,_cal[key])

def project(layer,x,ring=None):
    ptr,pw,table=layer._mi250_plan
    if (x.ndim!=2 or x.shape[0] not in table or x.dtype!=torch.bfloat16 or
            x.shape[1]!=layer.weight.shape[1] or x.device!=pw.device or
            not x.is_contiguous() or x.data_ptr()%16 or layer.weight.data_ptr()!=ptr):
        return None
    m=x.shape[0]
    stream=torch.cuda.current_stream(x.device)
    if ring is None:
        y=x.new_empty((m,pw.shape[0]))
        _call(x,pw,y.data_ptr(),stream,table[m])
        return y
    if m not in (7,8) or m not in ring.tables or layer.weight.shape!=(5120,1024):
        return None
    from .xring import lib
    y=x.new_empty((m,5120))
    phase=ring.phase.data_ptr()
    _call(x,pw,ring.buffers[ring.rank],stream,table[m],phase)
    ring.comm.all_reduce(ring.send,ring.ack,stream=stream)
    rc=lib.smallop(stream.cuda_stream,ring.buffers,ring.rank,y.data_ptr(),m*640,
                   ring.tables[m].data_ptr(),2 if m in ring.rotated else 1,phase)
    if rc:
        raise RuntimeError("gfx90a peer reduction failed",rc)
    return y
