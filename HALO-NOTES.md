# Halo Competition: working notes

Condensed from `HALO-CONTEXT-README.md` (same folder, full source text).
`[L123]` is a line number in that file. Last updated: Dec 6, 2026.

## 1. Status

| Item | State |
| --- | --- |
| Team | 3 persons. Team lead and GitHub handle: not recorded |
| Track type | Post-training (`ft-*`) |
| Model / track ID | Proposed Dec 7: `nvidia/Nemotron-Orchestrator-8B` on `ft-nemotron`. Pending: teammates' agreement, a Discord yes that it counts for `ft-nemotron`, and team acceptance of its non-commercial licence. Fallback: Qwen3.5-9B or Qwen3-4B on `ft-hf` |
| Project idea | Dec 7: post-train an editor that repairs, edits and compresses small trained networks and adds rules to game policies, WEBench-style (section 16). GUI grounding (section 14) is parked |
| Credits | All claimed (confirmed by Pranav, Dec 5) |
| Setup script, private repo, GitHub App | Not done (confirmed by Pranav, Dec 5) |
| First Halo run on Modal | Not done (confirmed by Pranav, Dec 5) |

## 2. Dates

- **Cutoff: Dec 13, 11:59 PM PT = Dec 14, 07:59 UTC = Dec 14, 1:29 PM IST.** Confirmed by Pranav, Dec 5.
- The Dec 10 CET date in the FAQ page [L2031], the competition README [L2233, L2444] and the main README [L2527] is stale. Ignore it.
- Judging: Dec 14-20. Winners: Dec 21.
- Nothing pushed after the cutoff counts, on GitHub or on HuggingFace. The date written in a commit does not count.

## 3. Rules that disqualify or zero a submission

- No Halo, no prize. Use `whitehalo==1.3.0` (not `halo`), Halo 1.3.0, the `competition` branch, and the 1.3.0 vLLM image.
- No prompt injection against reviewers, human or automated. No appeal.
- Training data must not overlap the eval set or the judges' fresh items (exact and near-duplicate check).
- A large drop on the general check (instruction following, general knowledge, math, tool use) disqualifies. A clear drop costs points.
- Private repo stays private until results. Collaborators = the team. Maximum 4 persons who have ever committed.
- No private code sharing with other teams. No secrets in the repo or its history.
- Credit reused published work in `builds_on`. Report loopholes privately, do not use them.
- A model that the submitted recipe did not produce, or results we did not get, break the Terms (§5.1d).

## 4. How post-training is judged [L337-446]

| Criterion | Points |
| --- | --- |
| Objective result on our eval and on fresh items, as the judges measure it | 35 |
| Usefulness | 20 |
| Data and evals make sense and drive the result | 20 |
| Writeup (no AI slop; text generated in one go costs points) | 25 |

The judges do these steps, in this order:

1. Rerun our eval command on the base model and on our checkpoint: same sampling settings, 3 seeds. Numbers must match within noise.
2. Fresh items: new items of the same type, from our eval generator if it has one. The gain must hold. An eval with a generator is thus an advantage.
3. Contamination check: training data against eval and fresh items.
4. General check on a private fixed set.
5. Data review: 100 random training rows must be what the writeup says.
6. Efficiency claims (tokens, tool calls, latency) are measured on the same serving setup.
7. Top 5 per track: retrain from our recipe and seed, then steps 1 and 2 again.

Limits for the rerun:

- 30 minutes for everything except training and evaluating. Eval: 2 hours maximum, on vLLM.
- Must work on the public Halo image. A pinned `pip install` at the start of the command is permitted.
- Sandbox with downloads only; uploads only to partner services. The judges use their own partner keys.
- Our eval interface is our own: define and document the arguments for model and seed. Preferred shape: a separate eval script that calls a vLLM endpoint given as `VLLM_SERVER_URL`. Include the vLLM launch command. State the GPU type in `run.hardware`.

## 5. Deliverables checklist

- [ ] HF model (checkpoint or LoRA adapter), public at submission, with a model card that says it is for the White Circle Halo Competition and was trained with Halo.
- [ ] HF datasets (training, synthetic, eval), public at submission, with dataset cards, sources and licences.
- [ ] Data generation code, with the names of the models or harnesses that generated the data.
- [ ] Training recipe: Halo config, seed, exact command, all modifications.
- [ ] Eval: code, data, one command that scores a model, numbers for base and tuned model.
- [ ] `competition/submission.yaml` (no extra keys, `final_review: true`) and `competition/SUBMISSION.md`.
- [ ] Writeup on a HuggingFace Space or Lovable, open without sign-in. A markdown file in the fork is not sufficient.
- [ ] X post that links the writeup; its address goes in `finetune.post`.
- [ ] Trajectories archive, secrets removed (see section 11).
- [ ] Final code pushed to the public fork (`git push public <branch>`), identical to the private repo.

The writeup must contain: what and why; method; before/after results and why these benchmarks; how to reproduce; third-party models and datasets with versions; `**Team lead:** @handle`; a "Platforms used" table.

## 6. Track and model options

| Track | Models that count | Notes from the Halo docs |
| --- | --- | --- |
| `ft-hf` | Any HF model that no partner track names (example: Qwen3) | Qwen3 dense is the reference family. Qwen3-4B LoRA fits 1 GPU (25.4 GiB peak; QLoRA 7.9 GiB). Online GRPO works. No model-partner prize. |
| `ft-gemma` | Any Gemma 4 variant, CellGemma | Gemma 4 26B-A4B (MoE): SDPA only, online GRPO works, LoRA adapts the language model only. A dense Gemma 4 checkpoint is refused for online RL [L5508]. |
| `ft-mistral` | Any Mistral model, Ministral 3 8B included | Ministral 3 8B is dense; online weight sync works with `rollout_adapter_sync: false`; recipes run unpacked. Mistral Small 4 has no online RL. |
| `ft-gpt-oss` | gpt-oss | gpt-oss-20b (MoE). Online GRPO works. LoRA ran on the release. |
| `ft-nemotron` | Any Nemotron model | No online RL at all; offline GRPO only. Lightning is 30B-A3B. |
| `ft-inkling` | Inkling 2 Mini / Small | Mini: LoRA on one card. No rollout engine serves it, thus no online RL. Small is 594B. |
| `ft-meta` | Muse Spark Open, Muse Glimmer | Glimmer is 30B. Support is on the branch, not in the 1.3.0 image. Spark needs 8x B300. |

One judged submission per team per track. The same method on two models is permitted as two branches, but one strong submission is recommended.

## 7. Method cheat sheet [L4461-5137]

| Method | Data columns | `halo launch` name | Extra infrastructure |
| --- | --- | --- | --- |
| SFT | conversations (`prompt`) | `sft` | none |
| DPO / SMPO | `prompt`, `chosen`, `rejected` | `dpo` / `smpo` | none (DPO holds a reference model) |
| KTO | `prompt`, `completion`, `label` | `kto` | none |
| Offline GRPO | `prompt`, `completions`, `rewards` | `grpo/offline` | none |
| Online GRPO (RLVR) | `prompt`, `answer` | `grpo/online` | separate vLLM server |
| Async GRPO with environments | `prompt` (+ `answer`) | `grpo/environmental` | vLLM or SGLang + Ray |

SFT:

- A row longer than `max_length` is dropped, not truncated. Check the log for the number of dropped rows.
- `assistant_message_template` must match the chat template byte for byte. If it does not, the loss stays flat ("Could not find response key" warnings).
- `packing: true` needs an explicit `max_length`.
- Learning rate: `1e-4` in the LoRA recipes; `2.5e-6` to `5e-6` for a full fine-tune.
- Set `log_decoded_samples: true` one time to see what the model sees.

Preference: start with SMPO (no reference model). `rewards/accuracies` must go above 0.5 early.

Offline GRPO:

- One row is one group: all completions of a prompt in the same row (usually 4-16).
- `halo run score-offline-grpo` writes the rewards from the YAML `rewards` list. It does not resume.
- Learning rate near `5e-6`. Set `max_completion_length` above the longest completion.

Online GRPO:

- Start the vLLM server first, on GPUs that the trainer does not use. On Modal or HF Jobs, run trainer and server as two connected workloads.
- Default reward: 1.0 when the last `\boxed{...}` equals `answer`. Other terms: `format`, `judge` (OpenRouter), `reward_model`, `whitecircle`.
- `num_generations` >= 4. Set `max_completion_length`. Leave `top_p`, `top_k`, `min_p`, `repetition_penalty` off.
- QLoRA is refused. Attention LoRA works.
- If rewards are all zero, read `<output_dir>/completions/` (parquet).

Config:

- Copy the nearest file in `examples/` and keep its comments.
- `dataset` and `rewards` can only be set in the YAML, not on the command line.
- An unknown key stops the launch (`max_length`, not `max_seq_length`). Booleans are `true` / `false` only. GRPO configs take no `max_length`.
- Most examples set `report_to: wandb`. Without a W&B key, add `--report_to=none`.
- Smoke test: `--max_steps=5 --save_strategy=no --report_to=none`.

## 8. Compute [L3774-4460]

| Where | GPU request | Halo image |
| --- | --- | --- |
| Modal | `"H100"`, `"H200"` (`:8` maximum) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Modal | `"B200"` | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` |
| HF Jobs | `--flavor h200` (x2/x4/x8) | hopper image |
| HF Jobs | `--flavor rtx-pro-6000` | blackwell image + `--attn_implementation=sdpa` |

- Prices: Modal H100 about $3.95/h, B200 about $6.25/h. HF Jobs H200 $5.00/h, RTX PRO 6000 $2.75/h.
- Three Modal grants ($600) give about 150 H100-hours. Only Modal credits pool into one workspace.
- Modal: use `modal.Image.from_registry(...).entrypoint([])`, a Volume with `version=2`, `volume.commit()` before return, and `wh.InlineConfig` for our own dataset. Set `HALO_IN_CONTAINER=1` if `whitehalo` looks for Docker.
- The cookbook jobs run Halo from the image, not from our checkout. Changes to Halo code do not reach them unless we mount the checkout at `/workspace`.
- HF Jobs: paid plan necessary, default timeout 30 minutes (set `--timeout`), keep outputs in a Storage Bucket.
- First run (from the root of the private repo, on a GPU machine):
  `whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none`
- `save_strategy: "no"` writes no weights. Use `save_strategy: steps` with `save_only_model: true`, or `--push_to_hub=true`.
- Set a workspace budget. Stop idle GPUs and GPU Spaces.

## 9. Partner platforms and best-use prizes [L448-516]

To enter a best-use track, list the platform in three places: `partner_tracks` in the manifest, section 6 of the manifest, and the "Platforms used" table in the writeup (what ran there, how much).
IDs: `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`.

| Platform | Per person | Good use | Limits |
| --- | --- | --- | --- |
| Modal | $200 | Training, sweeps, sandboxes for RL rollouts (`--halo-rollout-backend modal`) | 8 GPUs per container |
| HuggingFace | 150 credits | Jobs, GPU Space for the demo, model and dataset hosting | GPU Spaces run until stopped |
| NVIDIA Brev | $100 | GPU VMs | Idle instances cost credits |
| Nebius Token Factory | $150 | Bulk synthetic data with open models; base-vs-tuned judging | Token Factory only, no GPUs |
| OpenRouter | $15 | Judges and small batches; Halo's `judge` reward uses it | Small budget; set a key limit |
| Mistral | $100 + Pro | Data generation and labels | |
| Meta | $100 | Data generation and labels | |
| Baseten | $200 | Rollout sandboxes, model APIs for data | No GPUs |
| Firecrawl | 10,000 credits | Real-world data, Alexandria (Stack Exchange, arXiv, HF Hub), web tools in RL | 10 requests/min; scrape = 1 credit/page; set a crawl limit; keep `source_url` and licence per row |
| Tavily | 50,000 credits | Web search | Guide page is empty |
| Lovable | 100 credits | Writeup host, demo, dashboard | |
| White Circle | $500 | Policy reward in GRPO, reward-hacking detection | See below |

White Circle [L2085-2198]:

- $0.0025 per request, thus $500 gives 200,000 checks. One request per completion per `whitecircle` term.
- Promo limit: 5 checks per second. Set `rollout_actor_budget` low and `max_retries: 8`.
- Works with online GRPO, environmental GRPO, and offline scoring. A single-turn task scored in offline GRPO qualifies for the best-use prize.
- Keep all policies in one JSON file. Create them with `whitehalo run create-whitecircle-policies` (use `--dry-run` first).
- Agents: `view: full`. Policies must judge tool arguments, or set `allow_unjudged: ["tool"]`.
- The region of the key (`us` / `eu`) must match the config. In a team, redeem your own code before you join a teammate's project.
- A strong writeup shows the hack without the policy and the policy that prevents it.

## 10. Repo workflow [L1518-1710, L2305-2330]

1. The team lead runs the setup script one time:
   `curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh && bash setup.sh`
2. It makes `<lead>/halo-private` (work here), `<lead>/halo` (public fork, for the final submission), and a local clone on branch `work`.
3. Install the `halo-competition` GitHub App on the two repos only.
4. The lead commits `base_commit` with the first change, pushes `work`, and adds the teammates as collaborators.
5. Teammates: `git clone -b work https://github.com/<lead>/halo-private`, then `git remote add halo https://github.com/whitecircle/halo.git`. A plain clone lands on `main`, which has no `competition/` folder.
6. Push frequently. The App logs all pushed branches each 30 minutes (50 branches maximum) and sends no reply.

Limits: no file larger than 10 MB; changed files below 100 MB in total, history included; no symlinks, no submodules; no checkpoints or datasets in git. If we merge the tip of `competition`, write that tip into `base_commit`.

Licences: changes to Halo are under the Halo License; our separate code and data are Apache-2.0; the model follows the licence of its base model.

## 11. Trajectories [L1614-1642]

- "Best projects overall" ($30k / $15k / $10k) judges the work with coding agents. Without trajectories we are not in that track. The `ft-*` score is not affected.
- Send only the sessions for this project. Remove secrets (`trufflehog filesystem ./trajectories`), then `tar -czf trajectories.tar.gz trajectories/`.
- Upload to a HuggingFace repo (public at submission) and put the address in `trajectories`. An archive below 10 MB can be committed.
- The guide's table does not list Devin CLI. Find the export method or ask in Discord.

## 12. Open items

1. Select the project idea (measurable, useful, eval with a generator, feasible on the credits).
2. Select the model, and thus the track ID.
3. Record the team lead handle; run the setup script; add collaborators.
4. First `whitehalo` run on a Modal H100.
5. Find how to export Devin CLI sessions for the trajectories archive.
6. Gaps in the source file: the NVIDIA page stops at [L1413], the Tavily page is empty, the Modal and HF Jobs cookbook links are missing.

## 13. Index of the source file

| Lines | Content |
| --- | --- |
| 1-37 | Pranav's handoff notes |
| 337-446 | Post-training track |
| 448-516 | Best-use tracks |
| 517-597 | Prizes |
| 598-1456 | Credits, one page per partner |
| 1457-1517 | Compute |
| 1518-1710 | How to submit |
| 1711-1773 | Teams |
| 1838-2024 | Discord FAQ (Dec 4, the most recent answers) |
| 2085-2198 | White Circle reward |
| 2204-2480 | Competition-branch README (change log to Dec 4) |
| 2983-3157 | Terms |
| 3269-3773 | Quickstart, installation, `whitehalo` |
| 3774-4460 | Modal, HuggingFace Jobs |
| 4461-5137 | Methods: SFT, preference, offline / online / async GRPO |
| 5138-5282 | Writing a config |
| 5283-5656 | Supported models and matrix |

## 14. Project direction: GUI grounding (in discussion, not decided)

Working preference (Pranav, Dec 5): do all web searches through the Firecrawl MCP.

Task: screenshot + instruction -> click point. Check by code: the point is in the target box. Requirement from Pranav: the smallest usable model. Target: all screens (web, desktop, mobile), not only browsers.

Halo limits for this task: image data works for SFT, DPO, KTO, SMPO only; GRPO is text-only [L5352]; images cannot be packed [L5339]; Halo has no audio tower support [L1934]; two Dec 4 image-row fixes are on the branch, not in the 1.3.0 image, so launch from the checkout (see "Settled from the docs" below).

Base scores on ScreenSpot-v2, as web pages report them on Dec 5 (not measured by us; settings differ between sources):

| Model | Size | Desktop / Mobile / Web | Source |
| --- | --- | --- | --- |
| LFM3-VL-2B | 2B | 95.5 / 92.2 / 89.9 | vectorwire.ai ScreenSpot board |
| Qwen3-VL-2B | 2B | 86.7 average | arXiv 2610.19100, table 2 |
| LFM2.5-VL-3B | 3.1B | 78.7 / 81.2 / 82.2 | Liquid AI blog on HF, Aug 2026 |
| InternVL3.5-2B | 2.4B | 79.9 / 86.2 / 79.9 | same blog |
| Qwen3.5-2B | 2.3B | 63.8 / 69.7 / 65.9 | same blog |
| Gemma 4 E4B | 8B on file | 45.8 / 60.3 / 47.6 | same blog (DeskForge card: 46.86 average) |
| Gemma 4 E2B | 5.1B on file, 2B effective | 28.1 / 42.9 / 22.4 | same blog |
| LFM2-VL-3B | 3.1B | 6.0 / 7.6 / 2.5 | same blog |

Prior work (credit in `builds_on` if we reuse data or method):

- `docling-project/DeskForge-Gemma4-E4B`: LoRA (rank 8) on the language model, 200K examples. ScreenSpot-v2 46.86 -> 79.56, ScreenSpot-Pro 1.83 -> 21.95.
- `patrickballou/gui-assist-grounder`: Qwen3.5-2B + LoRA, SFT on an OS-Atlas slice, then GRPO. Dev 86.27 -> 87.00. Oct 2026 hackathon.
- Smol2Operator (HF blog, Sep 2025): SmolVLM2-2.2B from zero grounding, with the AGUVIS data.
- ShowUI-2B, UI-TARS-2B, GUI-Actor-2B: grounders on Qwen2-VL-2B.
- One search found no grounding fine-tune of Gemma 4 E2B. One search is not proof.

Datasets:

| Dataset | Content | Licence |
| --- | --- | --- |
| `ServiceNow/GroundCUA` | Real desktop screenshots, 87 apps, Windows / macOS / Linux | MIT |
| `docling-project/DeskForge-1M` | 1.21M desktop observations, 19 Linux apps | MIT |
| `OS-Copilot/OS-Atlas-data` | Mobile, desktop, web; 816 GB | Apache-2.0 |
| `AutoGUI/AutoGUI-v1-702k` | 702k grounding and captioning tasks | CC-BY-4.0 |
| `allenai/MolmoPoint-GUISyn` | 36K synthetic screens from HTML (desktop, mobile, web), HTML source included | Apache-2.0 |
| `OS-Copilot/ScreenSpot-v2` (eval only) | 1,272 targets: mobile 501, desktop 334, web 437 | Apache-2.0 |
| ScreenSpot-Pro (eval only) | High-resolution professional apps | Repo is MIT |

Model sizes found: Gemma 4 E2B, E4B, 12B, 26B-A4B, 31B. Qwen3-VL dense 2B, 4B, 8B, 32B. Qwen3.5-2B (Apache-2.0). LFM2-VL and LFM2.5-VL 450M, 1.6B, 3B (LFM Open License v1.0: Apache-based, free commercial use below $10M revenue).

Open risks: Gemma 4 E2B has an audio tower; Halo validated Gemma 4 only on 26B-A4B; the gain for E2B is an inference from the E4B result; ScreenSpot-v2 and OS-Atlas data come from the same team, so check overlap before training on OS-Atlas.

### Partner models for this task (Dec 5, Firecrawl searches)

| Track | Smallest vision model | Base score | Notes |
| --- | --- | --- | --- |
| `ft-gemma` | Gemma 4 E2B (2B effective) | About 31 on ScreenSpot-v2 | E4B fine-tune is public proof that the family learns the task (+33 points) |
| `ft-mistral` | Ministral 3 3B (3.4B language model + 0.4B vision encoder, Apache-2.0) | Not found for 3B. 14B: 22% on a 150-item ScreenSpot sample (`ukanwat/custral-14b-lora`) | That project (MLX, 4-bit, 13k examples, lr 2e-5, vision frozen) stopped at 30-34%. Halo validated only the 8B, for 20 steps |
| `ft-nemotron` | Nemotron Nano 12B v2 VL | 42.8 on ScreenSpot-v2 | 12B; Halo support for this model not found |
| `ft-inkling` | Inkling 2 Mini (26.4B) | Not found | Not small |
| `ft-meta` | Muse Glimmer 30B | 93.3 on ScreenSpot-v2 | No room for gain |
| `ft-gpt-oss` | None | - | gpt-oss has no image input |

Proposed training method: SFT + LoRA on the language model with the vision encoder frozen; click point as integers 0-1000. Optional stage 2: SMPO on pairs mined from the model's own wrong clicks (GRPO cannot take images in Halo). Public evidence says second stages add little (custral: no gain; gui-assist GRPO: +0.7), so data size and image resolution come first.

Settled from the docs (no Discord question necessary): the rerun uses our submission, not the Halo inside the image. `base_commit` names the commit of the `competition` branch that our work starts from [L1594], the judges clone our diff and run it [L415], and the eval runs from our submission [L1953]. The setup script starts the repo from the branch tip, so a setup on or after Dec 5 already contains the Dec 4 image-row fixes. If later fixes are necessary: merge the branch tip and move `base_commit` to it. Our own launches must run from the checkout (`whitehalo launch` from its root, or the checkout mounted at `/workspace`), because the Modal and HF Jobs cookbook jobs run the Halo inside the image [L2286, L2298].

Also settled from the docs (checked again on Dec 5, after two questions that the docs already answered):

- Fresh items: the judges make them from our eval generator if it has one; if not, they write items themselves [L408]. The eval job can download packages, binaries and a toolchain, and a pinned `pip install` at the start of the command is permitted [L2001]. Thus a headless browser download is permitted. The generator time is in the 30-minute limit, because only training and evaluating the model are outside it [L2001, L2007]. Keep the generator fast.
- Eval interface: we define the arguments for model and seed, and the judges run our command as written [L1997].
- Eval serving: vLLM is preferred, not required [L1999]. An eval inside the training image is accepted but less preferred.
- General check for a single-purpose model: case by case; say in the writeup that the model is single-purpose [L2015].
- Public datasets and prior work: any dataset is permitted with credit and a dataset card [L2017]; reused published work goes in `builds_on`, and credit is only for what we add [L1666].
- Trajectories: use the export feature of the tool; ask in Discord only if there is none [L1654]. If export is not possible, say so in the submission [L1639]. First find how Devin CLI exports sessions.

To test ourselves (not a Discord question): does a headless browser install and start inside the public Halo image, with its system libraries, and how many minutes does it take?

Still open for Discord (only if we select Gemma 4 E2B): if we remove the audio tower, does the model still count for `ft-gemma`? The docs say to strip the tower [L1935] and that a modified base is compared with the model we started from [L1932], but they do not name the track.

## 15. Project direction: weight-space programming (WSP), from Dec 6

What it is (web pages, Dec 6, through Firecrawl; not our measurements):

- WSP: a general-purpose LLM reads and writes the weights of a different network directly, with no gradient descent. Three skills: read (say what a network computes), fix (edit weights to repair a fault), write (weights from a specification). Source: MIT CSAIL blog, Nov 2, 2026, https://rikiyat.github.io/blog/weight-space-programming/
- Only frontier closed models do it well. IWIBench (arXiv 2611.08647): best reward 0.46 (GPT-6.1 Sol); open-weight models 0.055 (Nemotron 3 Ultra), 0.046 (DeepSeek V4.1 Flash), 0.014 (GLM 5.3). The authors think it is a recently trained ability.
- Self-WSP (arXiv 2611.28833): Qwen3.5-0.8B as its own editor shows little understanding; random search gets equal results on GSM8K. The paper names "train a model to propose edits" as a next step and says to compare with random search at the same budget.
- Turing Institute replication: writing weights is "compiling hand-designed programmes"; reading is "mostly reading the input layer"; open-weight models lag.
- Chandan Singh's report (csinva.io): an agent wrote transformer weights in closed form for ten algorithmic tasks. Reward hacks seen there: constants moved to buffers, lookup tables, a fit on the eval set.
- One search found no open model that was post-trained for WSP. One search is not proof.

Proposed task: spec <-> weights for very small networks. Write: natural-language spec -> weights in a sparse text format. Read: weights -> the function as a formal expression. Check by execution: load the weights, run all test inputs, compare with a reference function.

Proposed training: (1) SFT + LoRA on pairs from our own compiler (exact truth, two directions); (2) offline GRPO in rounds: sample completions, execute them, reward = share of test inputs correct, train, repeat. Stage 2 is necessary, not optional: for the families that the compiler covers, the compiler is already exact, so the value of the model is in the specs that have no compiled answer.

Baselines to report: base model, compiler (covered families only), random search at the same budget, a frontier model on a small sample.

Main risks: usefulness (very small networks only); a 4B model may not learn it (not measured); the setup is not done and about 7.5 days remain.

### IWIBench links and facts (checked Dec 6, live fetch)

- Paper: https://arxiv.org/abs/2611.08647
- Code: https://github.com/hcltech-robotics/iwibench (last commit Nov 12, 2026)
- Project page: https://hcltech-robotics.github.io/iwibench/
- Dataset and environment: https://huggingface.co/datasets/hcltech-robotics/iwibench (code and original data are MIT; Gemma terms apply to weight patches)
- It is an RL environment, not only a benchmark. The editor model changes the weights of Gemma 3 4B IT (gated checkpoint, CUDA necessary) with four tools: `read_weights`, `write_weights`, `run_target`, `inspect_target`. One episode permits 64 editor turns, 128 tool calls and 262,144 target forward tokens.
- 1,000 tasks in ten families: 850 train and 150 test. 355 published editor rollouts with traces and weight patches.
- It uses the Verifiers library, not Halo. A Halo run would need a custom environment that wraps it.
- Correction to my technique table of Dec 6: public frontier-model traces exist here (355 rollouts), so "SFT on frontier-model traces" does not need OpenAI credits. The set is small and many rollouts fail.

## 16. Pivot (Dec 7): target = small trained networks, guide = WEBench

Checked on Dec 7 through Firecrawl (web pages, not our measurements):

- WEBench (github.com/StanfordBioinformatics/WEBench, 1 commit, Dec 1, 2026; paper arXiv 2611.37841): 210 tasks, 10 categories (Construct, Repair, Edit, Compress, Convert, Merge, Adapt, Read, Diagnose, Verify). Astra (gpt-6-astra): 1,218 of 1,461 counted instances passed. "Weights alone" tasks: 448 of 448 passed. "Data the solver cannot see": 514 of 742. 239 of 243 failures are on networks trained on real images; 163 of 243 failures used none of the 50 test runs.
- WEBench, 30 hardest instances: Astra 6.2 29/30, Claude Fable 5.2 22/29, Gemini 4 Neon 18/30, GPT-6.1 Sol 17/30, GLM 5.3 6/30, DeepSeek V4 Pro 1/30, Kimi K3.1 Pro 0/30.
- WEBench harness: code in a sandbox, network runs only through an EXECUTE block (50 runs, sample cap per run), 90 replies, 60 min tool time, one SUBMIT, torch/tensorflow/jax imports blocked, "fitting to outputs" is a rule break. A failure counts only where a solution is shown.
- ModelZooDataset: CC-BY 4.0, Zenodo. MNIST CNN-s = 2,464 parameters (3 conv + 2 fc, from index_dict.json). MNIST record 16.8 GB in all; `mnist_seed.zip` 649 MB, hyp zips 3.2-5.5 GB. Zoos: MNIST, Fashion-MNIST, SVHN, USPS, CIFAR-10 (CNN-s, CNN-l), STL-10, EuroSAT, ResNet-18 (CIFAR-10/100). Zoo types: seed, hyp_fix, hyp_rand.
- PhaseTransitionModelZoo: CC-BY 4.0. Not small nets: ResNet-18/50, ViT, GPT-2, PINN MLP; 11K-900M parameters. Full set not released yet; only two samples (ResNet-18, ResNet-50, 192 models each).
- G.pt: BSD-2. MNIST MLPs 2.1M checkpoints / 68 GB; CIFAR-10 CNNs 11.3M / 275 GB; CartPole MLPs 10M / 82 GB. CartPole scoring needs IsaacGym and Python 3.8. Dec 7 check: the checkpoint zips (`http://learn2learn.eecs.berkeley.edu/checkpoint_datasets/{mnist,cifar10,cartpole}.zip`, the URLs in `Gpt/download.py`) return 404, and the directory listing is empty. Only the G.pt diffusion models are still there (`pretrained_models/mnist_loss.pt`, 6.05 GB). No Hugging Face mirror found. The `data_gen/` scripts (BSD-2) can make new checkpoints.
- Atari model zoo: TensorFlow >0.8 <2.0 (no TF 2), gym Atari, last commit May 2020.
- Halo: dense-family async GRPO ran only on Qwen3-0.6B. Qwen3.5 dense uses hybrid linear attention; the Hopper Triton fix (Dec 2) is on the branch tip, not in the 1.3.0 image. Qwen3.5-9B recipes seen in the docs: SMPO, DPO, KTO (8 GPUs). Qwen3-4B has 1-GPU SFT LoRA and offline GRPO recipes.

### Partner-track model options for the WEBench-style editor (Dec 7, HF Hub data + Halo docs)

| Model | Track | Architecture, size | Licence (HF metadata) | Halo support |
| --- | --- | --- | --- | --- |
| nvidia/Nemotron-Orchestrator-8B | ft-nemotron? | Qwen3ForCausalLM (fine-tune of Qwen3-8B), 8.19B, stored F32 (32.8 GB) | NVIDIA License: non-commercial research only | Qwen3 dense path: SFT, online and async GRPO (dense families) |
| nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | ft-nemotron | nemotron_h (hybrid Mamba), 3.97B, custom code | nvidia-nemotron-open-model-license | Nemotron-H: SFT; no online RL; offline GRPO. Halo ran Nemotron-H only on Lightning/Super VL and tiny models |
| nvidia/NVIDIA-Nemotron-Nano-9B-v2 | ft-nemotron | nemotron_h, 8.89B | nvidia-open-model-license | as above |
| nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | ft-nemotron (named model) | nemotron_h MoE, 31.6B | openmdw-1.1 | SFT ran 20 steps at EP8 on B300; no online RL |
| nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 | ft-nemotron? | LlamaForCausalLM, 4.51B (May 2025) | nvidia-open-model-license | generic dense path |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 | ft-nemotron? | Gemma4ForConditionalGeneration (fine-tune of gemma-4-E4B-it), 8.0B | openmdw-1.1 | dense Gemma 4: refused for online RL |
| google/gemma-4-26B-A4B-it | ft-gemma | gemma4 MoE, 26B total / 4B active | apache-2.0 (link: gemma_4_license) | SFT, LoRA at ep1, online GRPO at ep2, async GRPO on vLLM and SGLang; White Circle cookbook template |
| google/gemma-4-E2B-it, E4B-it, 31B-it | ft-gemma | gemma4 dense (E2B/E4B any-to-any, audio tower) | apache-2.0 | dense Gemma 4: refused for online RL |
| google/gemma-4-12B-it | ft-gemma | gemma4_unified (new model type) | apache-2.0 | not in Halo docs |

Prizes: every track pays $5k / $3k / $1k. Partner extras: Google DeepMind $2k / $1k / $0.5k credits; NVIDIA one RTX 5080; HuggingFace $5k / $3k / $2k credits.
Open question for Discord: does a Nemotron-named model on another architecture (Orchestrator-8B on Qwen3, Bolt-E4B on Gemma 4) count for ft-nemotron? The FAQ says "Any Nemotron model"; the track table names Nemotron 3.5 Lightning.

### Orchestrator-8B vs Qwen3.5-9B (Dec 7, model cards + ToolOrchestra paper arXiv 2511.21689)

- Orchestrator-8B: Qwen3-8B + SFT + GRPO for orchestration. Its HLE 37.1%, FRAMES and tau2 results are for the composite system: it calls GPT-5, GPT-5-mini, Qwen2.5-Coder-32B, Qwen2.5-Math-72B/7B, Llama-3.3-70B, Qwen3-32B, Tavily search, a code sandbox. No standalone score is in the card. config: 36 layers, max_position_embeddings 40,960, torch_dtype bf16 but the weights are stored F32 (32.8 GB). Chat template: Qwen3 `<tool_call>` JSON, `<think>` / `reasoning_content`. Card: "for research and development only".
- Qwen3.5-9B: Qwen3_5ForConditionalGeneration (vision + language), 9.65B, Apache-2.0, Feb 2026. Hybrid layout 8 x (3 x Gated DeltaNet + 1 x Gated Attention). Context 262,144. Thinking mode on by default. Card scores: BFCL-V4 66.1, TAU2-Bench 79.1, MMLU-Pro 82.5, IFEval 91.5, LongBench v2 55.2 (Qwen3-30B-A3B-Thinking-2507 in the same table: BFCL-V4 42.4, TAU2 41.9).
- No source compares the two models directly.

## 17. Plan (Dec 7, proposed; pending team + Discord)

Editor: `nvidia/Nemotron-Orchestrator-8B` (`ft-nemotron`). Fallback: Qwen3.5-9B (`ft-hf`), same pipeline.

Part 0, confirm: teammates; Discord (does Orchestrator-8B count for `ft-nemotron`?); licence (NVIDIA non-commercial research); teacher model (Mistral, API with tool calls).

Part 1, pilot (24 tasks, no training):
- Networks: ModelZoo MNIST CNN-s (`mnist_seed.zip`); 4 G.pt-style MLPs (784-10-10, 7,960 params, G.pt `data_gen/train_mnist.py` recipe at fd07225, CPU); 4 Gymnasium CartPole policies.
- Categories (24 tasks): Repair 7 (CNN 5, MLP 2); Edit 12 (CNN class edit 5, CartPole rule edit 5, MLP 2); Compress 5 (CNN). Report each sub-type apart. Each task: text, hidden hint, reference solution, grader (fixed x kept on a hidden test split).
- Tools (same set for every category, network type and teacher): describe_network; weight_stats; read_weights (sliced, capped); write_weights (sliced, capped); transform_units (negate / scale / zero); permute_units; remove_units (Compress); add_units (Edit, capped by the task's size limit); run_target (classifier: probe ids or a class; policy: state vectors or probe states); run_episodes (policies only, probe seeds); reset; submit. Probe budgets per episode. Hidden test split never reachable. Context limit 40,960 tokens: the MLP is the worst case.
- Runs: scripted solver (gate ~100%), baselines (no-op, random, least-squares last layer, magnitude pruning), base Orchestrator zero-shot in vLLM (bf16), and 4 teacher runs: Mistral Large 4 and GLM-5.4 (both on the Mistral API), each with and without the hint (96 teacher episodes). Pick the teacher by passing traces per dollar.
- Checks: vLLM tool-call parser for the Qwen3 `<tool_call>` format; Halo SFT renders tool-call rows (`log_decoded_samples`).
- Rule: MLP and held-out traces never go into training data.

Part 2, training: repo setup -> full data (scripted + filtered hinted-teacher traces, hint removed) -> SFT LoRA (Qwen3-8B recipe, 1x H100) -> environmental GRPO (custom env, 2x H100) or expert iteration -> eval (held-out: one ModelZoo dataset, MLP zoo 200 x w10 + 100 x w32, LunarLander; 3 seeds; baselines; general check vs base) -> submission.

Dates: Dec 7-8 confirm + build pilot; Dec 9 pilot; Dec 10 data + SFT; Dec 11 RL; Dec 12 eval; Dec 13 submission; Dec 14 AM buffer.

### Teacher choice (Dec 7, docs.mistral.ai pricing and reasoning pages)

- Mistral API prices per M tokens (input / cached input / output): Mistral Large 4 $0.7 / $0.07 / $2.1 (1M context, 1,050B total / 52B active, always reasons, `reasoning_effort` low|medium|high, default high, returns a thinking chunk); GLM-5.4 and GLM 5.3 $1.4 / $0.14 / $4.4; Magistral Medium $2 / - / $5; DeepSeek V4.1 Flash $0.3 / $0.007 / $1.2; Mistral Small 4 $0.15 / - / $0.6. The pricing FAQ says $0.5 / $1.5 for "Mistral Large"; the price table and model card say $0.7 / $2.1.
- Prompt caching: set `prompt_cache_key` per episode; cached tokens bill at the cached price; hits are not guaranteed; `usage.prompt_tokens_details.cached_tokens` shows them.
- No Mistral model is in WEBench's comparison. GLM 5.3: 6/30 on WEBench's 30 hardest instances.
- Pilot: Mistral Large 4 and GLM-5.4, each on all 24 tasks with and without the hint. Keep the model with more passing traces per dollar. GLM-5.4 is not on the reasoning page (GLM 5.3 takes low / high / max); check its `reasoning_effort` values first.

## 18. Pilot and data build results (Dec 7-8; details in editor/results/final_scale_report.md)

- Pilot (24 tasks, no checklist): base Orchestrator 0.23; Large 4 no hint 0.46, GLM-5.4 0.51; answer hints leaked into 24/24 hinted traces -> answer hints banned.
- Compress dropped (probe-fit beat every model). Tool remove_units removed.
- Checklist prompt (fixed, in weditor/prompts.py) + medium reasoning: Large 4 0.72 on 19 pilot tasks (high effort 0.55; failures were 8,192-token cut-offs, not giving up).
- Pools: CNN 100 train / 20 test; CartPole 30 / 10; MLP 20 test only. 420 train / 60 test tasks; contamination check passed; fresh generator 6 s.
- Teacher run (420 tasks, Large 4 medium): $20.72; 118 kept. SFT set: 177 rows (118 teacher, 59 scripted = 1/3); remove 69, shuffle 48, scale 21, negate 17, redirect 12, rule 10. Token length median 7,177, max 32,851.
- TEST (60 tasks): base Orchestrator 0.14 +- 0.02 (3 seeds; 37/180 episodes were client timeouts under 48-way load); Large 4 0.66; probe-fit 64 / 256 / 2,000: 0.47 / 0.63 / 0.70; scripted 0.99.
- Private HF datasets: Son-Of-Zeus/halo-weditor-sft, halo-weditor-eval, halo-weditor-eval-results.
- Mistral spend: about $30 of $100.

## 19. Output limit 8,192 and the 28k prompt rule (Dec 8; code in editor/weditor/context.py)

What changed:
- One output limit, `STUDENT_MAX_OUTPUT_TOKENS = 8192` (`models.py`). The student, the teacher and the training filter (`filters.py`) all use it. Before, the student had 4,096 and the filter dropped any turn over 4,096.
- `run_episode` (teacher run, base eval, final eval: one code path) counts the full prompt before every model call, with Orchestrator's tokenizer and chat template (system prompt and the 11 tool definitions included, whichever model runs). Hard limit 40,960 - 8,192 = 32,768; threshold 28,000. Over 28,000, the oldest tool outputs are replaced one at a time with `[older output removed; run the tool again if you need it]` until under 28,000. The 2 newest tool outputs are never cut, and an output shorter than the placeholder is skipped. If it is still over, the episode stops with `stop_reason = context_overflow` before the request is sent. The network is then graded as it stands, exactly like an episode that used all 40 calls (the same `grade()` call; never 0, never skipped).
- A trace records `context_events` (which output, at which turn, tokens before and after), `max_prompt_tokens`, a `prompt_tokens` value per turn, and the flag `context_truncated`. `weditor.eval` summaries now also count `stop_reasons`, `context_truncated` and `context_overflow`; means are unchanged.
- Old teacher traces (made without the rule) are not cut. `python -m weditor.filter_traces --in X --out Y` drops every row over 28,000 tokens at any turn (measured as the row is trained, with earlier reasoning in the prompt), on top of the old filter, and prints the drops per task type. `scripts/finalize_scale.py` applies the same rule.
- A new row from a run where live truncation happened is dropped by `keep_trace` (`context_truncated_in_episode`): early turns saw the full output that the stored row no longer shows.

Numbers (`scripts/context_check.py`, report in `staging/context_check/report.json`; CPU only, real tokenizer, stand-in nets of the real shapes):
- Real SFT rows (177: 118 teacher, 59 scripted), prompt before the last assistant turn. As trained (reasoning included): median 7,126, p95 22,223, max 32,777; 3 rows over 28,000 (all teacher), 1 over 32,768. As sent to the model (no earlier reasoning): median 5,877, max 28,037; 1 row over 28,000. The rule would trigger on 3 of 177 rows as trained (1 of 177 as sent) and on no scripted row.
- Worst case, 40 tool calls (30 model turns max, so 10 turns with 2 calls), always the largest real tool outputs (1.3k to 1.4k tokens): without the rule the prompt reaches 35.6k (CartPole) and 54.8k (CNN) even with no assistant text. With the rule it stays under 28,000 and the episode ends normally at the call budget.
- The rule only cuts tool outputs. If every assistant turn has 1,000 or more visible tokens, the prompt is mostly assistant text: the episode stops as `context_overflow` after 23 to 24 calls (CNN, CartPole). At 300 tokens per turn the 40 calls fit. At 8,192 tokens per turn it stops at turn 6 to 8.
- Not yet checked against a real vLLM server: compare `turns[i].usage.prompt_tokens` with `turns[i].prompt_tokens` in the first eval run.

Local test note: the real nets (`editor/data/`) are not in the repo. The tests were run on stand-in nets (same shapes, CNN trained 1 epoch on MNIST). One test, `test_cartpole_reference_fixed_and_kept_on_generated_task`, needs the real CartPole policy and fails on the stand-in with and without these changes.

## 20. Earlier-turn reasoning sent back at inference (Dec 8; Option A, chosen by Pranav)

- Mismatch found: our SFT rows carry `reasoning_content` on every assistant turn, and the Orchestrator-8B chat template keeps `<think>…</think>` for earlier assistant turns that come after the last user message. The runner sent earlier assistant turns back with `content` only, so at inference the model saw no earlier reasoning. 117 of 118 teacher rows and 59 of 59 scripted rows render differently in the two cases.
- Change (Option A): in `run_episode` (`editor/weditor/runner.py`, and the mirror `editor/staging/eval/fresh_generator_code/weditor/runner.py`), the assistant message added to the history now also gets `reasoning_content` when the reply has reasoning. Test: `editor/tests/test_reasoning_roundtrip.py`.
- vLLM 0.34.0 evidence (the eval's vLLM version): the request validator renames a message's `reasoning_content` to `reasoning` (`entrypoints/openai/chat_completion/protocol.py:578-603`), and the message parser writes it back under both names (`renderers/chat_utils/chat_message.py:654-659`). A CPU reproduction with vLLM's own request and parse code gave a prompt identical to the training render plus the generation prompt (6 `<think>` blocks; 0 when no reasoning is sent). Not yet checked against a live server.
- Context impact, 177 SFT rows, prompt before the last assistant turn: max prompt 28,037 -> 32,777 tokens; rows over 28,000: 1 -> 3; rows over 32,768: 0 -> 1; rows where the live rule ends in `context_overflow`: 0.
- Risk: truncation only replaces tool outputs, never reasoning. When every turn has 1,000 or more reasoning tokens, a worst-case 40-call episode ends in `context_overflow` (CNN after 33 calls, CartPole after 34). At the realistic teacher lengths (median 12, p90 465 tokens per turn over all turns) all 40 calls fit. In the 177 rows, with every cuttable tool output replaced, the remaining prompt is at most 12,944 tokens, so reasoning alone does not overflow there.
- Still different: 13 of 118 teacher rows contain later `user` messages (nudges). The template drops the reasoning of assistant turns before the last user message, so these rows still differ slightly between training and inference.

## 21. Blank reasoning sent back as empty `<think>` blocks (Dec 8)

Finding (CPU check on the H200 base eval traces, `orchestrator-eval-h200/seed{0,1,2}`):
- 3,529 of 4,137 assistant turns (85.3%) produced only whitespace reasoning (`"\n"` 3,484, `"\n\n"` 45). vLLM 0.34.0 returns that whitespace rather than an empty string. The runner's `if out.get("reasoning"):` is true for `"\n"`, so it stored `reasoning_content = "\n"`, and the Orchestrator template renders such a history turn as an empty `<think>\n\n</think>` block.
- Counted over all later-turn prompts, 82.6% of the earlier assistant blocks were empty think blocks; all 180 episodes had at least one. The earlier base run (before Option A) and the teacher SFT rows (`teacher-train.filtered.jsonl`, 130 rows) have none: their turns without reasoning render with no think tag.
- Not the cause of the turn-1 reasoning drop: turn 0 had real reasoning in all 180 episodes, yet turn 1 reasoned in only 11/180 (6.1%) in the H200 run, against 180/180 in the earlier base run. Later turns reasoned in 9.9% of cases after an empty previous block and 14.5% after a real one. A turn tends to reason when it is the first assistant turn after a user message (the task, or a nudge: 11/11 after a nudge).

Fix:
- `editor/weditor/runner.py` and the staging mirror: `if out.get("reasoning"):` -> `if (out.get("reasoning") or "").strip():`. A non-blank reasoning string is stored unchanged (not stripped). The turn record in the trace still keeps the raw reasoning.
- Tests: `editor/tests/test_reasoning_roundtrip.py` checks that `"\n"`, `"\n\n"` and `""` add no `reasoning_content` and render with no `<think>` tag, and that real reasoning is still sent back verbatim.

## 22. Switch to turn off sending reasoning back (Dec 8; approved by Pranav)

- `WEDITOR_SEND_REASONING` (default `"1"`, on). With `"0"`, `run_episode` never attaches `reasoning_content` to history assistant turns, so the model sees earlier turns without their reasoning (the pre-Option-A inference format). The trace's `turns` still record each turn's reasoning, and the trace records `send_reasoning: true/false`. Code: `editor/weditor/runner.py` and the staging mirror. Tests in `editor/tests/test_reasoning_roundtrip.py`.
- `editor/jobs/orchestrator_eval.py`: the results upload folder comes from `UPLOAD_DIR` (default `orchestrator-eval-h200`), so a variant run can upload to a new folder such as `orchestrator-eval-h200-noreason` without touching earlier results. Test in `editor/tests/test_orchestrator_eval_job.py`.
- Purpose: one H200 seed-0 run with `WEDITOR_SEND_REASONING=0`, to see whether sending earlier reasoning back is what makes the base model stop reasoning after turn 1.
