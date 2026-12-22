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

# Lyric Rewrite LoRA

A LoRA fine-tune of Qwen2.5-0.5B-Instruct that rewrites one line of everyday complaint into 1–3 lines of pop-lyric-styled Chinese — borrowing the cadence and phrasing of familiar Mandarin lyrics, swapping in the keywords of the complaint, and adding a punchline when needed.

[简体中文](./README_zh_CN.md)

## Intended Use

For **research, entertainment, and learning only**. Outputs are stylized text meant to be funny; quoted or adapted lyric fragments remain the property of their original authors.

> **Notice**: outputs are AI-generated content. When deploying or redistributing generated content, comply with applicable AI-content labelling rules and mark it as AI-generated.

## Status

<!-- STATUS -->
Adapter weights are available in the **v1.1 Release**: download `lyric-lora-weights.zip` and extract to `./adapter` (`adapter_model.safetensors` + `adapter_config.json` are the only files in that archive).
<!-- /STATUS -->

## What you need

This repo is a **LoRA adapter**, not a standalone model. Two components are required at runtime:

1. **Base model** — `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB, download from Hugging Face / ModelScope)
2. **This adapter** — `adapter_model.safetensors` (from the v1.1 Release)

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

msg = "<|im_start|>user\n<complaint><|im_end|>\n<|im_start|>assistant\n"  # replace <complaint> with a Chinese complaint
enc = tok(msg, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.85)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Example outputs

Inputs and outputs are in Chinese; see [README_zh_CN.md](./README_zh_CN.md) for sample pairs.

## Training

- Base: `Qwen/Qwen2.5-0.5B-Instruct` (LoRA r=16, alpha=32, target modules q/k/v/o/gate/up/down proj)
- Data: 594 pairs — 72 hand-written seeds + 522 synthesized pairs (lyric-line retrieval + LLM rewriting, rule-filtered); the reference lyric-line bank came from a local lyric reference collection (not redistributed here; this repo contains no lyric corpus)
- 3 epochs, cosine LR 1e-4, bf16 on a single GPU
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
- Output may contain lyric-like phrasing similar to existing songs; rights remain with the original authors; this repo includes no lyric corpus and content will be removed upon a rights-holder request
