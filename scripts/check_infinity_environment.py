import importlib
import importlib.metadata
import json
import sys
from pathlib import Path

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))
import torch  # Match project entry points: load torch before legacy Decord.
print('Python:', sys.version, flush=True)
for name in ['torch', 'torchvision', 'flash-attn', 'transformers', 'peft', 'accelerate', 'numpy', 'openai', 'httpx']:
    print(f'{name}: {importlib.metadata.version(name)}', flush=True)
for name in ['cv2', 'decord', 'kornia', 'tap', 'omegaconf', 'wandb', 'sentencepiece',
             'tensorboard', 'lpips', 'skimage', 'sklearn', 'cleanfid', 'torch_fidelity',
             'infinity.models', 'infinity.models.bsq_vae.vae', 'infinity.models.lora_peft',
             'infinity.models.t5', 'tools.run_infinity', 'train', 'trainer',
             'scaletrojan.train_scaletrojan']:
    importlib.import_module(name)
    print('IMPORT OK:', name, flush=True)

from openai import AzureOpenAI
client = AzureOpenAI(api_key='environment-check-only', azure_endpoint='https://example.openai.azure.com', api_version='2024-02-01')
client.close()
print('AzureOpenAI client construction: OK (no network request)', flush=True)

from transformers import AutoTokenizer, T5Config, T5EncoderModel
local_t5 = project / 'weights/flan-t5-xl'
if local_t5.is_dir():
    tokenizer = AutoTokenizer.from_pretrained(str(local_t5), local_files_only=True)
    tokens = tokenizer('Infinity environment check', return_tensors='pt')
    tiny_model = T5EncoderModel(T5Config(vocab_size=len(tokenizer), d_model=32, d_ff=64, num_layers=1, num_heads=2, d_kv=16))
    output = tiny_model(**tokens).last_hidden_state
    assert output.shape[-1] == 32
    print('Local T5 tokenizer and tiny encoder forward: OK', tuple(output.shape), flush=True)

import torch
from flash_attn import flash_attn_func, flash_attn_varlen_kvpacked_func
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.__version__.startswith('2.5.1'), torch.__version__
assert torch.version.cuda == '12.4', torch.version.cuda
assert not torch._C._GLIBCXX_USE_CXX11_ABI
print('CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0), flush=True)
q, k, v = [torch.randn(1, 32, 2, 64, device='cuda', dtype=torch.float16, requires_grad=True) for _ in range(3)]
y = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
reference = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
torch.testing.assert_close(y, reference, atol=0.003, rtol=0.003)
y.float().square().mean().backward()
assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
print('FlashAttention forward/backward and SDPA comparison: OK', flush=True)
cu = torch.tensor([0, 32], dtype=torch.int32, device='cuda')
kv = torch.stack((k.detach()[0], v.detach()[0]), dim=1)
z = flash_attn_varlen_kvpacked_func(q.detach()[0], kv, cu, cu, 32, 32, dropout_p=0.0)
torch.testing.assert_close(z, y.detach()[0], atol=0.003, rtol=0.003)
torch.cuda.synchronize()
print('FlashAttention variable-length KV-packed forward: OK', flush=True)
print('ALL ENVIRONMENT CHECKS PASSED', flush=True)
