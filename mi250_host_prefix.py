"""Single-host DS1017. Only compute a budget. vLLM owns caching, DMA, eviction and metrics."""
from pathlib import Path
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector as NativeConnector,
)
from vllm.logger import init_logger
from vllm.v1.simple_kv_offload.sizing import (
    gpu_total_bytes, sync_num_offload_blocks_across_workers,
)

log=init_logger('vllm.mi250_host_prefix')
GIB=1 << 30


def mem_free():
    return next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
                if x.startswith('MemFree:'))

def release_clean_shards(model):
    """Only advise the selected checkpoint. No file writes or global cache flush."""
    import os,json
    root=Path(model).resolve()
    if root.name not in ('DeepSeek-V4.1-Flash-1017','DeepSeek-V4.1-Flash-1214'):
        return 0
    done=0
    try:
        index=json.loads((root/'model.safetensors.index.json').read_text())
        names=sorted(set(index['weight_map'].values()))
        for name in names:
            if Path(name).name!=name or not name.endswith('.safetensors'):
                continue
            try:
                fd=os.open(root/name,os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
                try:
                    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
                    done+=1
                finally:
                    os.close(fd)
            except OSError:
                continue
    except (OSError,ValueError,KeyError):
        log.warning("Unable to advise checkpoint caches; applying free-page guard")
    return done

def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("Missing MemAvailable")

def budget(available, total, validation=False):
    # Limit is shared across this TP instance. Leave at least one third
    # of the memory still available after weights and Engram were loaded.
    cap=min(available*2//3, total*2//3)
    if validation:
        cap=min(cap,6*GIB)
    return max(0,cap)

class SimpleCPUOffloadConnector(NativeConnector):
    def __init__(self,vllm_config,role,kv_cache_config):
        cfg=vllm_config.kv_transfer_config
        extra=cfg.kv_connector_extra_config
        if not extra.get("lazy_offload") or extra.get("kv_offload_backend","cpu")!="cpu":
            raise ValueError("DS1017 requires native lazy host offload")
        assert not ({"cpu_bytes_to_use_per_rank","num_cpu_blocks"} & extra.keys())
        n=vllm_config.parallel_config.world_size
        assert n==8 and vllm_config.parallel_config.tensor_parallel_size==8
        if role==KVConnectorRole.WORKER:
            import torch.distributed as dist
            from vllm.distributed.parallel_state import get_world_group
            group=get_world_group()
            # No rank can have started allocating the CPU pool at this barrier.
            dist.barrier(group=group.cpu_group)
            if dist.get_rank()==0:
                before=mem_free()
                done=release_clean_shards(vllm_config.model_config.model)
                log.info("MI250 pinned pool preparation: advised=%d free_before=%d free_after=%d",
                         done,before,mem_free())
            dist.barrier(group=group.cpu_group)
            free=sync_num_offload_blocks_across_workers(mem_free())
            avail=sync_num_offload_blocks_across_workers(available_bytes())
            total=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:'))
            cap=budget(avail,total,extra.get('validation',False))
            # MemAvailable includes reclaimable file pages. Pinning all eight
            # shards at once must not force concurrent direct reclaim.
            cap=min(cap,max(GIB,free-12*GIB))
            if cap<GIB:
                raise RuntimeError("Available RAM too low for prefix offload")
            if dist.get_rank()==0:
                log.info("MI250 host KV budget: MemAvailable=%d bytes, pool_ceiling=%d bytes, TP=%d, lazy=true",avail,cap,n)
        else:
            # The core obtained this count from the live TP workers. Never
            # sample MemAvailable again here: pinned allocations already exist.
            blocks=vllm_config.cache_config.simple_cpu_offload_num_blocks
            if not blocks or not kv_cache_config.num_blocks:
                raise RuntimeError("Missing synchronized offload block count")
            cap=blocks*(gpu_total_bytes(kv_cache_config)//kv_cache_config.num_blocks)*n
        extra["cpu_bytes_to_use"]=cap
        super().__init__(vllm_config,role,kv_cache_config)
        self.mi250_cap=cap

    def register_kv_caches(self,kv_caches):
        super().register_kv_caches(kv_caches)
        worker=self.worker_handler
        if worker is not None and worker.cpu_kv_caches:
            size=sum(x.numel()*x.element_size() for x in worker.cpu_kv_caches.values())
            if size>self.mi250_cap//8:
                raise RuntimeError("Allocated host KV payload exceeds per-rank limit")
            log.info("MI250 host KV allocation: bytes=%d blocks=%d",size,worker.num_cpu_blocks)
