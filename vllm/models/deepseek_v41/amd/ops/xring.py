import ctypes as C
from pathlib import Path
import torch
import torch.distributed as dist
P,I=C.c_void_p,C.c_int
ptrs=P*8
lib=C.CDLL(str(Path(__file__).with_name('libxring.so')))
lib.op.argtypes=[P,P,I,P,I,P,I]
lib.op.restype=I
lib.arrive.argtypes = [P, P, I]
lib.arrive.restype = I
lib.fan53.argtypes=lib.op.argtypes
lib.fan53.restype=I
lib.smallop.argtypes=lib.op.argtypes+[P]
lib.smallop.restype=I
lib.allocate.argtypes=lib.attach.argtypes=[P,P]
lib.release.argtypes=[P,I]
class Ring:
    def __init__(self,comm,group):
        self.fast=True
        self.group=group
        self.comm=comm
        self.rank=dist.get_rank(group)
        self.device=torch.device("cuda",torch.cuda.current_device())
        self.tables={}
        self.buffers=ptrs()
        assert dist.get_world_size(group)==8
        buf=P()
        h=C.create_string_buffer(64)
        rc=lib.allocate(C.byref(buf),h)
        if rc:raise RuntimeError('share alloc',rc)
        handles=[None]*8
        dist.all_gather_object(handles,h.raw,group=group)
        for r,raw in enumerate(handles):
            if r==self.rank:self.buffers[r]=buf
            else:
                p=P()
                rc=lib.attach(C.byref(p),raw)
                if rc:raise RuntimeError('open',rc)
                self.buffers[r]=p
        self.send=torch.ones(1,device="cuda",dtype=torch.int32)
        self.ack=torch.zeros_like(self.send)
        self.phase=torch.zeros_like(self.send)
        torch.cuda.synchronize()
        dist.barrier(group=group)
    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        for i,p in enumerate(self.buffers):
            if i!=self.rank:assert lib.release(p,0)==0
        dist.barrier(group=self.group)
        assert lib.release(self.buffers[self.rank],1)==0
    def calibrate(self,sizes,stream):
        # Use a fixed 128-element rank fingerprint to identify native rounding
        # order. Only schedules that match every output chunk are eligible.
        v=torch.randn((8,128),device='cpu',dtype=torch.bfloat16,generator=torch.Generator().manual_seed(424)).cuda()
        def ref(order):
            a=v[order[0]]
            for j in order[1:]:a=(a+v[j]).bfloat16()
            return a
        orders=["45760132","45106732","45237601","15423760","23760154","06754231","01542376","01675423","45231067","23106754","06154237","24310675","13067542","67542310","24376015","37601542","57423106","67015423"]
        patterns=torch.stack([ref([int(j) for j in order]) for order in orders])
        yes=[]
        self.rotated=set()
        for m in sizes:
            x=v[self.rank].repeat(m*40)
            z=self.comm.all_reduce(x,stream=stream).reshape(-1,128)
            # Compare every scalar, no assumptions about how the ranks are routed.
            match=(z[:,None,:]==patterns[None,:,:]).all(-1)
            yes.append((match.sum(1)==1).all())
            self.tables[m]=match.int().argmax(1).byte()
        tables=torch.cat([self.tables[m] for m in sizes]).cpu()
        expected=tables.clone()
        dist.broadcast(expected,src=dist.get_global_rank(self.group,0),group=self.group)
        if not torch.equal(tables,expected):
            yes=[torch.zeros_like(q) for q in yes]
        mask=torch.stack(yes).int().cpu()
        dist.all_reduce(mask,op=dist.ReduceOp.MIN,group=self.group)
        self.tables={m:self.tables[m] for m,t in zip(sizes,mask.tolist()) if t}
        self.rotated={m for m,t in self.tables.items() if t.max().item()>1}
        # Fail closed on any tested shape or rank with a different reduction order.
        passed=[]
        rnd=torch.Generator(device=self.device).manual_seed(72012+self.rank)
        for m in self.tables:
            x=torch.empty((m,5120),device=self.device,dtype=torch.bfloat16)
            out=torch.empty_like(x)
            ok=torch.ones((),device=self.device,dtype=torch.bool)
            for j in range(5):
                x.normal_(generator=rnd)
                if j%2:x.mul_(2.**(self.rank-3))
                if j==2:x[::2].zero_()
                ref=self.comm.all_reduce(x,stream=stream)
                self.run(x,out,stream)
                ok.logical_and_((ref.view(torch.int16)==out.view(torch.int16)).all())
            passed.append(ok)
        if passed:
            mask=torch.stack(passed).int().cpu()
            dist.all_reduce(mask,op=dist.ReduceOp.MIN,group=self.group)
            self.tables={m:t for (m,t),v in zip(self.tables.items(),mask.tolist()) if v}

    def fence(self, stream):
        if self.fast:
            code = lib.arrive(stream.cuda_stream, self.buffers, self.rank)
            if code:
                raise RuntimeError("MI250 peer synchronization launch failed", code)
        else:
            self.comm.all_reduce(self.send,self.ack,stream=stream)

    def run(self,x,out,stream):
        st=stream.cuda_stream
        tab=self.tables[x.shape[0]].data_ptr()
        n=x.numel()//8
        if x.shape[0]<=10:
            ph=self.phase.data_ptr()
            rc=lib.smallop(st,self.buffers,self.rank,x.data_ptr(),n,tab,0,ph)
            if rc:raise RuntimeError("snapshot",rc)
            self.fence(stream)
            rc=lib.smallop(st,self.buffers,self.rank,out.data_ptr(),n,tab,2 if x.shape[0] in self.rotated else 1,ph)
            if rc:raise RuntimeError("peer reduce",rc)
            return
        for stage in range(3):
            if stage:self.fence(stream)
            p=x if stage==0 else out
            if stage and x.shape[0] in (24,32,48,64,72,96,128):
                rc=lib.fan53(st,self.buffers,self.rank,p.data_ptr(),n,tab,stage)
            else:
                rc=lib.op(st,self.buffers,self.rank,p.data_ptr(),n,tab,3 if stage==1 and x.shape[0] in self.rotated else stage)
            if rc:raise RuntimeError("MI250 peer collective failed",stage,rc)
