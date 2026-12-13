# Gradient-Free Weight-Space Programming with Nemotron-Orchestrator-8B

## Track

- Track: ft-nemotron
- Model: nvidia/Nemotron-Orchestrator-8B
- Best-use tracks: modal, lovable
- Team lead: @Son-Of-Zeus (Pranav V)
- Team members: Uthaya Murthy and Varghese K James
- Public submission branch: Son-Of-Zeus/halo, pranav
- [Project announcement on X](https://x.com/build_with_vp/status/2132203765201777077)

## How the agent programs weights

Nemotron writes Python to inspect another network’s weights, test edits on probe examples and change its behavior without backpropagation or gradient descent on that network. In the featured MNIST repair, the agent reversed a layer’s weight signs and solved for the output weights using closed-form ridge regression. We checked the repair on hidden images.

We trained Nemotron with Halo SFT on scripted edits, merged the adapter and trained a fresh LoRA with GRPO. The training reward penalized gradient-based edits to the target network. The benchmark measures task success.

## Result

In one Hugging Face job on a single H200, the original model solved **101/354 episodes (28.53%)**. GRPO v4 checkpoint 64 on merged SFT v3 epoch 2 solved **262/354 (74.01%)**, a gain of **45.48 percentage points**. Mean reward rose from 0.4126 to 0.8368.

| Suite | Original | Checkpoint 64 |
|---|---:|---:|
| Hard | 30/102 | 92/102 |
| Transfer | 21/84 | 70/84 |
| ModelZoo MNIST | 50/168 | 100/168 |

Across all 354 episodes per model, checkpoint 64 used **41.7% fewer tool calls** (2,308 → 1,346), including 48.1% fewer Python calls (1,963 → 1,019). Mean turns per episode fell from 6.590 to 3.836 (41.8%). In this paired H200 run, the full evaluation took 28.1% less wall time (1,090.7 → 783.9 seconds). See the [original](artifacts/paired-h200/base-summary.json) and [checkpoint 64](artifacts/paired-h200/trained-summary.json) summaries.

Both models ran the same 118 tasks with matching initial network hashes and sampling seeds 0, 1 and 2. Each episode counted equally. A reward of at least 0.95 counted as solved. See the [paired results](artifacts/paired-h200/paired-results.csv).

## How to reproduce

[Writeup and demo](https://halotrifecta.lovable.app/) · [Lovable source](https://github.com/Son-Of-Zeus/White-Circle-Halo-Competition-Trifecta) · [Checkpoint 64](https://huggingface.co/Son-Of-Zeus/Nemotron-8B-Weight-Space-Programming) · [Backbone](https://huggingface.co/Son-Of-Zeus/Nemotron-8B-WSP-SFT-Merged) · [SFT adapter](https://huggingface.co/Son-Of-Zeus/Nemotron-8B-WSP-SFT) · [Dataset](https://huggingface.co/datasets/Son-Of-Zeus/halo-wsp-py-v4)

Run the following command in an isolated evaluation environment with no credentials. Replace `trained` with `base` to score the original model.

```bash
python -m editor.wsp_py.score trained
```

The paired run used preloaded weights, local data and a local vLLM endpoint. The scorer loads frozen initial weights. The generator remains available for fresh tasks. See [the hash checks](../editor/wsp_py/README.md) and serving requirements.

## What it builds on

We built the task generator, scripted demonstrations and reward logic on Halo and NVIDIA Nemotron-Orchestrator-8B. Transfer uses UCI digits via scikit-learn. ModelZoo uses MNIST and pretrained CNNs from [Schürholt et al.](https://doi.org/10.5281/zenodo.6632087). See [source credits and pilot work](../editor/NOTICE).

## Limits

Training and evaluation use separate generation seeds. Some hard tasks use familiar instructions and objectives, but different network weights can require different repairs. ModelZoo uses independently pretrained MNIST networks. All suites use the same Python interface.

On a [preliminary capability screen](artifacts/paired-h200/capability-screen.csv), checkpoint 64 passed 68/72 checks versus 72/72 for the original model. Three misses contained correct answers with extra formatting. Broader capability retention remains unverified.

## Coding agent sessions

[Redacted Codex logs](trajectories.tar.gz) cover two Halo sessions. We could not find a Grok Bot export option or local session file. Reconstructing its main and helper sessions page by page would have exceeded the remaining weekly usage allowance.

## Acknowledgment

- Rules read and accepted by: @Son-Of-Zeus, 2026-12-12
