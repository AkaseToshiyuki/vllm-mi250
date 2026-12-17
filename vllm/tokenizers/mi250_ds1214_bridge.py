"""Serve 1214 text and media using the checked release encoder."""
from . import mi250_ds1214_encoding as native

def prepare1214(messages):
    pos=0
    for msg in messages:
        if msg['role']=='developer':
            # The vLLM V4.1 renderer puts developer content under the user marker.
            msg['role']='user'
        content=msg.get('content')
        if isinstance(content,list):
            out=[]
            for part in content:
                kind=part.get('type')
                if kind in ('text','input_text','output_text'):
                    out.append({'type':'text','text':part.get('text') or ''})
                elif kind in ('image_url','input_image','image_pil','image_embeds'):
                    out.append({'type':'image','url':'slot:'+str(pos)})
                    pos+=1
                elif kind=='tool_reference':
                    out.append({'type':'text','text':part.get('name') or ''})
                else:
                    raise ValueError(f'Unsupported content part: {kind!r}')
            msg['content']=out
        msg.pop('content_blocks',None)
    return pos

def render1214(self,conversation,order,kwargs,thinking,effort):
    # Preserve the prior API's xhigh alias (75) with release-native effort syntax.
    if effort == "xhigh": effort = 75
    count=prepare1214(conversation)
    add=kwargs.get('add_generation_prompt',True)
    cont=kwargs.get('continue_final_message',False)
    if cont and conversation and conversation[-1]['role']=='assistant':
        conversation[-1]['wo_eos']=True
    try:
        raw,media=native.encode_messages(conversation,
             thinking_mode='thinking' if thinking else 'chat',reasoning_effort=effort,
             drop_thinking=kwargs.get('drop_thinking',True),return_multi_modal_data=True)
    except (AssertionError,NotImplementedError,KeyError,TypeError) as exc:
        raise ValueError('Invalid DeepSeek 1214 conversation') from exc
    slots=[int(im['url'].removeprefix('slot:')) for im in media['images']]
    if sorted(slots)!=list(range(count)):
        raise ValueError('Image count mismatch after ordering tool results')
    if order is not None: order.extend(slots)
    if not add and len(raw.special_spans)>=2:
        a,b=raw.special_spans[-2];c,d=raw.special_spans[-1]
        if b==c and d==len(raw) and raw[a:b]==native.ASSISTANT_SP_TOKEN and raw[c:d] in (native.thinking_start_token,native.thinking_end_token):
            raw=native._Prompt(raw[:a],raw.special_spans[:-2])
    if not kwargs.get('tokenize',True):
        return raw
    if not slots and len(raw) >= 32768:
        from .encode65 import encode_long
        ids = encode_long(raw, self, native)
    else:
        ids = native.tokenize_prompt(raw, self)
    limit=kwargs.get('max_length')
    if kwargs.get('truncation') and limit is not None and 0<int(limit)<len(ids):
        ids=ids[-int(limit):] if self.truncation_side=='left' else ids[:int(limit)]
    return ids
