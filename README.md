# VideoAnalyser

Real-time video understanding with a vision-language model (VLM):

```
video / camera ──► FrameSampler ──► DropOldestQueue ──► InferenceScheduler ──► TemporalStage
                  (FPS + downscale)  (bounded, drops     (token-budget admission,   (ordered 2-3 word
                                      stale frames)       concurrent VLM requests)   descriptions → events)
```

## Components

| Module | What it does |
|---|---|
| `sampler.py` | Keeps frames at a target FPS (timestamp based, works with variable frame rate) and downsizes them (default 2 FPS, 224 px wide, aspect kept). `realtime=True` releases frames on the source clock, like a live camera. |
| `frame_queue.py` | `DropOldestQueue`: a bounded asyncio queue. When full, the oldest unprocessed frame is discarded so results stay close to real time. |
| `scheduler.py` | `InferenceScheduler`: **Approach B** by default, one independent request per frame, with several in flight so vLLM can continuously batch them. Admission control keeps in-flight requests ≤ `max_concurrent_requests` and the sum of their estimated tokens (visual + prompt + output) ≤ `visual_token_budget`. Capacity is reserved before frames leave the queue, so waiting frames are still subject to drop-oldest. Results are re-ordered so downstream always sees frame order. `frames_per_request=2..3` switches to the **motion-aware mode** (consecutive frames in one prompt). |
| `tokens.py` | Planning estimate `N ≈ ceil(H/P)·ceil(W/P) / merge²`, per-request cost, and the theoretical "frames per budget" from the study. |
| `backends/` | Pluggable `VLMBackend`. `OpenAICompatibleBackend` talks to vLLM's OpenAI-compatible server (images as base64 data URLs). `MockBackend` is offline for tests/demos. Add a model by implementing `generate(frames, prompt, max_tokens)`. |
| `temporal.py` | `TemporalStage` reads ordered descriptions: merges repeats into timed segments (a description change = candidate event) and, optionally, asks a text model to summarise each window. |
| `pipeline.py` / `cli.py` | Wire it all together. |

## Quick start

```bash
pip install -e '.[video,dev]'
pytest

# Offline demo (no GPU)
videoanalyser synthetic --backend mock

# Real model: start vLLM, then point the pipeline at it
vllm serve Qwen/Qwen2-VL-2B-Instruct --max-model-len 8192 --limit-mm-per-prompt '{"image": 3}'
videoanalyser my_video.mp4 --fps 2 --width 224 --max-concurrent 4 --token-budget 4096 \
    --patch-size 14 --merge 2 --summarize

# Motion-aware mode: 3 consecutive frames per prompt
videoanalyser my_video.mp4 --frames-per-request 3

# Live camera, real-time pacing (drop-oldest kicks in when the model is slower than the sampler)
videoanalyser 0 --realtime
```

Every run prints frames sampled / dropped / described, peak tokens and requests in flight, and mean latency, which are the numbers needed to tune FPS, resolution and budget.

### Choosing the budget

`visual_token_budget` is the planning knob from the study: e.g. at P=14 a 224×224 frame is ~256 tokens, so a 4,096 budget admits up to ~14 concurrent single-frame requests once prompt and output tokens are counted. It is a client-side cap; vLLM's own `--gpu-memory-utilization` and `--max-num-batched-tokens` still bound what the GPU actually does. Once you have measured your model (below), pass the real number with `--tokens-per-frame`.

## Experiment: measure the real visual-token count per resolution

Not every VLM shrinks its token count when the input shrinks (fixed-size resize, dynamic resolution, patch merging and tiling all differ). `experiments/measure_visual_tokens.py` measures it for one model and compares it with `H·W/P²`:

```bash
# Offline, from the model's Hugging Face processor (no GPU needed)
pip install -e '.[experiment]'
python experiments/measure_visual_tokens.py processor --model Qwen/Qwen2-VL-2B-Instruct --out results/qwen2vl.json

# Against a running vLLM server, also measuring latency and throughput per resolution
python experiments/measure_visual_tokens.py server --model Qwen/Qwen2-VL-2B-Instruct \
    --requests 32 --concurrency 8 --out results/qwen2vl_server.csv
```

It reports, per resolution: the estimate, the measured tokens (`with image − text only`), their ratio, how many frames fit in `--budget`, the resolution the model actually used (when the processor reports it), and in server mode p50 latency and frames/s. If every resolution gives the same count, the model resizes to a fixed size and downscaling will not free budget for more frames.

Expect, for example, Qwen2-VL's 2×2 patch merge to make the measured count about ¼ of the plain `H·W/14²` estimate; use `--merge 2` to fold that into the estimate column.
