"""Independent PyTorch reference for the optional W4/W8 weight blocks."""
import torch

@torch.no_grad()
def quantize_matrices(net, mode):
    limit = {"w4": 7, "w8": 127}[mode]
    for weight in net.parameters():
        if weight.ndim != 2:
            continue
        for rows in weight.split(256):
            width = rows.shape[1]
            padded = torch.nn.functional.pad(rows,(0,(-width)%32)).reshape(len(rows),-1,32)
            peak = padded.abs().amax(-1,keepdim=True)
            scale = (peak/limit).to(torch.bfloat16).float()
            numerator = padded/torch.where(scale>0,scale,torch.ones_like(scale))
            values = (numerator.sign() * (numerator.abs()+0.5).floor()).clamp(-limit,limit)
            rows.copy_((values*scale).reshape(len(rows),-1)[:,:width])


def use_bf16_kv():
    """Round rotated keys and projected values just before eager Llama attention."""
    from transformers.models.llama import modeling_llama
    eager = modeling_llama.eager_attention_forward
    def attention(module, query, key, value, *args, **kwargs):
        return eager(module, query, key.bfloat16().float(), value.bfloat16().float(), *args, **kwargs)
    modeling_llama.eager_attention_forward = attention
