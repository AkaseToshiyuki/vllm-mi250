# SPDX-License-Identifier: Apache-2.0
"""Bounded chronological video frames for the image-only V4.1 renderer."""
import math
import os
import threading
from collections.abc import Mapping

from vllm.exceptions import VLLMValidationError

_decode_slots = threading.BoundedSemaphore(2)
MAX_VIDEOS = 2
MAX_FRAMES = 16

def _kind(part):
    if not isinstance(part,Mapping):
        return None
    kind=part.get("type")
    if kind:
        return kind
    return next((k for k in ("video_url","image_url","image_pil","image_embeds") if k in part),None)

def video_plan(messages,config):
    if os.environ.get("MI250_DSV41_MM")!="1":
        return None
    n=photos=0
    for msg in messages:
        blocks=msg.get("content")
        if not isinstance(blocks,list):
            continue
        for part in blocks:
            kind=_kind(part)
            if kind in ("video_url","input_video","video"):
                n+=1
            elif kind in ("image","image_pil","image_url","image_embeds","input_image"):
                photos+=1
    if not n:
        return None
    if n>MAX_VIDEOS:
        raise VLLMValidationError("At most 2 videos per request.",parameter="video_url")
    limit=config.get_multimodal_config().get_limit_per_prompt("image")
    frames=min(MAX_FRAMES,(limit-photos)//n)
    if frames<2:
        raise VLLMValidationError(f"Images and sampled video frames share {limit} image slots. Leave at least two per video.",parameter="video_url")
    return frames

def _decode(connector,part,number,cap):
    from PIL import Image
    url=part.get("video_url",part.get("video"))
    if isinstance(url,Mapping):
        url=url.get("url")
    if not isinstance(url,str) or not url.startswith(("data:video/","https://","http://")):
        raise VLLMValidationError("video_url requires an HTTP(S) URL or base64 video data URL.",parameter="video_url")
    if url.startswith("data:") and (len(url)>96*1024*1024 or ";base64," not in url[:128]):
        raise VLLMValidationError("Invalid or oversized video data URL (96 MiB encoded limit).",parameter="video_url")
    try:
        frames,meta=connector.fetch_video(url).media
        count=len(frames)
        if not 0<count<=cap:
            raise ValueError("unexpected frame count")
        indices=meta.get("frames_indices",[])
        fps=float(meta.get("fps") or 0)
        result=[{"type":"text","text":f"[Video {number}: {count} sampled frames in chronological order, no audio]"}]
        for i,arr in enumerate(frames):
            ts=""
            if i<len(indices) and math.isfinite(fps) and fps>0:
                ts=f", t={indices[i]/fps:.3f}s"
            result.append({"type":"text","text":f"[Video {number}, frame {i+1}/{count}{ts}]"})
            result.append({"type":"image_pil","image_pil":Image.fromarray(arr).convert("RGB")})
        result.append({"type":"text","text":f"[End video {number}]"})
        return result
    except Exception:
        raise VLLMValidationError("Unable to decode video within the request limits. Use a valid MP4 video.",parameter="video_url") from None

def expand_videos(messages,config,cap):
    from vllm import envs
    from vllm.connections import MediaRequestDownloadBudget
    from vllm.multimodal.media import MEDIA_CONNECTOR_REGISTRY
    from vllm.multimodal.media.base import MediaDecodedBudget
    with _decode_slots:
        connector=MEDIA_CONNECTOR_REGISTRY.load(
            envs.VLLM_MEDIA_CONNECTOR,
            media_io_kwargs={"video":{"num_frames":cap,"video_backend":"opencv","backend":"opencv"}},
            allowed_local_media_path="",
            allowed_media_domains=config.allowed_media_domains,
            decoded_budget=MediaDecodedBudget(),
            download_budget=MediaRequestDownloadBudget(),
        )
        out=[]
        n=0
        for msg in messages:
            content=msg.get("content")
            if not isinstance(content,list):
                out.append(msg)
                continue
            blocks=[]
            for part in content:
                if _kind(part) in ("video_url","input_video","video"):
                    n+=1
                    blocks.extend(_decode(connector,part,n,cap))
                else:
                    blocks.append(part)
            out.append({**msg,"content":blocks})
        return out
