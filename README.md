---
license: agpl-3.0
library_name: peft
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
tags:
- chinese
- lyric-rewrite
- lyrics
- humor
- text-rewriting
- lora
- qwen2.5
---

# Lyric Rewrite LoRA (歌词化改写)

A LoRA fine-tune of Qwen2.5-0.5B-Instruct that rewrites one line of everyday complaint into 1–3 lines of pop-lyric-styled Chinese — borrowing the cadence and phrasing of familiar Mandarin lyrics, swapping in the keywords of the complaint, and adding a punchline when needed.

[简体中文](./README_zh_CN.md)

## Intended Use

For **research, entertainment, and learning only**. Outputs are stylized text meant to be funny; quoted or adapted lyric fragments remain the property of their original authors.

## Status

Adapter weights are not uploaded yet. They will be attached to the **v1.0 Release** as `lyric-lora-weights.zip` once the LoRA training run finishes; `adapter_model.safetensors` + `adapter_config.json` are the only files in that archive.

## What you need

This repo is a **LoRA adapter**, not a standalone model. Two components are required at runtime:

1. **Base model** — `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB, download from Hugging Face / ModelScope)
2. **This adapter** — `adapter_model.safetensors` (from the v1.0 Release)

The adapter alone cannot generate text; it must be attached to the base model. To get a **single-file standalone model**, merge the adapter into the base with `model.merge_and_unload()` and save — the result is a normal ~1 GB model that needs no peft library.

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen2.5-0.5B-Instruct"                      # base model (fixed)
lora = "Hello666cpu/lyric-lora-qwen2.5-0.5b"             # trained LoRA model name
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
# Weights are on GitHub Release: download lyric-lora-weights.zip and extract to ./adapter
model = PeftModel.from_pretrained(model, "./adapter")

msg = "<|im_start|>user\n服务器怎么又红了？<|im_end|>\n<|im_start|>assistant\n"
enc = tok(msg, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.85)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Example outputs (target style)

| Input complaint | Output |
|---|---|
| 今天下雨好烦，在公交车上差点吐了 | 天青色等烟雨，而我在等公交；明知这是一场意外，你降落得太突然！ |
| 服务器怎么又红了？ | 我听见了雷声，像是你离开的声音，服务器退到了绝境，该配合你演出的我演视而不见！ |
| 改bug改到怀疑人生 | 简单点，改bug的方式简单点；递进的情绪请省略！ |
| 又加班到末班车都快没了 | 末班车像风一样，吹完它就走；加班的人，只能在站台独自等候！ |

## Training

- Base: `Qwen/Qwen2.5-0.5B-Instruct` (LoRA r=16, alpha=32, target modules q/k/v/o/gate/up/down proj)
- Data: hand-written (complaint → lyric-styled rewrite) pairs, built on a reference lyric-line bank parsed from a local Xue Zhiqian lyric collection (not redistributed here)
- Optional data expansion: lyric-line retrieval + LLM rewriting with rule filters
- 3 epochs, cosine LR, bf16 on a single GPU
- Prompt format: single user turn, **no system prompt** (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`)

## License & Attribution

**Original contributions in this repo** (the LoRA adapter weights `adapter_model.safetensors`, `adapter_config.json`, and the project training scripts) are licensed under the **GNU AGPL-3.0**; see [LICENSE](./LICENSE) for the full text.

**Base model** Qwen/Qwen2.5-0.5B-Instruct is released by the Qwen team at Alibaba Cloud under the Apache-2.0 license. This repo does not include the base weights. Please comply with its original license and attribution:
- Base model: Qwen/Qwen2.5-0.5B-Instruct (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Base model license: Apache-2.0

AGPL-3.0 scope: if you distribute a modified version of this adapter, or provide a modified version to users over a network, you must make the corresponding source available under AGPL-3.0. Third-party components (base weights, tokenizer data, quoted lyric fragments) retain their original licenses/rights and are not covered here.

## Known Limitations

- The training set is small; style quality scales with the amount of data added
- 0.5B base: world knowledge of real lyrics is limited, so some outputs are improvised lines rather than exact adaptations
- Lyric-based output may echo copyrighted lines; keep usage personal / non-commercial
