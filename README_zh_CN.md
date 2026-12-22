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

# 歌词化改写模型 LoRA（Lyric Rewrite）

基于 Qwen2.5-0.5B-Instruct 的 LoRA 微调：把一句日常吐槽改写成 1~3 句「像流行歌词」的中文句子——化用熟悉歌词的句式与旋律感，把吐槽里的关键词换进去，需要时补一句有梗的衔接。

[English README](./README.md)

## 用途

仅供**研究、娱乐与学习**。输出是风格化文本，图个乐；其中化用或引用的歌词片段版权仍归原作者所有。

> **声明**：输出为 AI 生成内容，部署或传播时请遵守《人工智能生成合成内容标识办法》等要求，以显著方式标明为 AI 生成内容。

## 状态

<!-- STATUS -->
适配器权重已发布到 **v1.1 Release**：下载 `lyric-lora-weights.zip` 解压到 `./adapter`（其中只有 `adapter_model.safetensors` + `adapter_config.json`）。
<!-- /STATUS -->

## 你需要什么

本仓库是 **LoRA 适配器**，不是独立模型。运行时需要两样东西：

1. **基座模型** — `Qwen/Qwen2.5-0.5B-Instruct`（约 1 GB，从 Hugging Face / ModelScope 下载）
2. **本适配器** — `adapter_model.safetensors`（来自 v1.1 Release）

适配器单独无法生成文本，必须挂在基座上才能运行。想要**单文件独立模型**：用 `model.merge_and_unload()` 把适配器合并进基座后保存，得到一个约 1 GB 的普通模型，加载时不再需要 peft 库。

## 使用

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen2.5-0.5B-Instruct"                      # 基座模型（固定）
lora = "Hello666cpu/lyric-lora-qwen2.5-0.5b"             # 训练好的 LoRA 模型名
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
# 权重在 GitHub Release：下载 lyric-lora-weights.zip 解压到本地 ./adapter
model = PeftModel.from_pretrained(model, "./adapter")

msg = "<|im_start|>user\n服务器怎么又红了？<|im_end|>\n<|im_start|>assistant\n"
enc = tok(msg, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.85)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## 示例输出（原创示例）

| 输入吐槽 | 歌词化输出 |
|---|---|
| 今天下雨好烦，在公交车上差点吐了 | 雨把整座城按了静音，我却在公交上翻江倒海；下一站，求你别再急刹！ |
| 服务器怎么又红了？ | 警报一响，整间机房都安静了；我盯着满屏的红，把咖啡一口喝成了勇气！ |
| 改bug改到怀疑人生 | 改到第一百个报错，我学会和红字握手言和，然后继续改！ |
| 又加班到末班车都快没了 | 末班车的尾灯，是我今晚唯一的月亮；追不上，就当作它替我下班！ |

## 训练

- 基座：`Qwen/Qwen2.5-0.5B-Instruct`（LoRA r=16, alpha=32, 目标模块 q/k/v/o/gate/up/down proj）
- 语料：594 条训练对 = 72 条手写金标 + 522 条合成（歌词行检索 + LLM 改写，经规则过滤去劣）；风格参考来自本地歌词素材库（仅作参考，不随仓库分发，仓库内不含任何歌词原文语料）
- 3 轮训练，cosine 学习率 1e-4，单卡 bf16
- 提示格式：单轮 user，**无 system prompt**（`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`）

## 许可与署名

**本仓库的原创贡献**（LoRA adapter 权重 `adapter_model.safetensors`、`adapter_config.json` 及本项目训练脚本）采用 **GNU AGPL-3.0** 许可证，完整文本见 [LICENSE](./LICENSE)。

**基座模型** Qwen/Qwen2.5-0.5B-Instruct 由阿里云 Qwen 团队发布，采用 Apache-2.0 许可证。本仓库不包含基座权重，使用时请遵守其原始许可与署名要求：
- Base model: Qwen/Qwen2.5-0.5B-Instruct (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Base model license: Apache-2.0

AGPL-3.0 义务范围：若你分发本 adapter 的修改版，或通过修改版向网络用户提供服务，需按 AGPL-3.0 向用户提供相应源码。第三方组件（基座权重、tokenizer 数据、所引用的歌词片段）保留其原有许可/权利，不受此约束。

## 已知局限

- 训练集规模小，风格质量取决于后续补多少数据
- 0.5B 基座对真实歌词的储备有限，部分输出是现编句子而非精确化用
- 输出可能带有与既有歌词相似的句式或片段，相关权利归原作者所有；本仓库不包含歌词语料，如权利人提出异议将立即删除相关内容
