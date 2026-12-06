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

## Football: passes, dribbles and interceptions

`videoanalyser.football` reuses the sampler and drop-oldest queue, replaces the VLM step with an object detector + tracker, and turns positions into events with a possession state machine.

```
video ─► FrameSampler (10 FPS, 1280 px) ─► DropOldestQueue ─► YOLO + ByteTrack ─► FootballAnalyzer ─► events
                                                                                   ├ TeamClassifier   (jersey colour)
                                                                                   ├ GroundMapper     (px -> metres)
                                                                                   ├ BallTracker      (gaps, speed)
                                                                                   └ PossessionDetector
```

Two rule sets are available (`--rules`):

**`quick` (default)**: decides from a few frames, like a viewer would. The *owner* is the nearest team-assigned player to the ball (within 2 m). A new owner must be seen in 2 consecutive analysed frames (~0.2 s).

| Event | Quick rule |
|---|---|
| **Dribble** | Same owner, and over the last ~0.5 s the ball and the owner both moved (≥ 0.8 m / 0.5 m) in the same direction. |
| **Pass** | Ownership moves to a teammate at least 3 m away. (A new tracker ID right where the old owner was is treated as the same player.) |
| **Interception** | Ownership moves to a player of the other team. |

Positions are **camera-compensated**: broadcast cameras follow the ball, so on screen a dribbler and the ball barely move. The pan between frames is measured with phase correlation (`camera.py`) and subtracted.

**`possession`**: the original, stricter state machine:

| Event | Rule (defaults, all configurable) |
|---|---|
| **Dribble** | A player holds the ball (within 1.5 m of their feet) and carries it at least 3 m. |
| **Pass** | Possession moves to a teammate, and the ball moved at ≥ 4 m/s or travelled ≥ 4 m. |
| **Interception** | Possession moves to an opponent who keeps it ≥ 0.6 s (shorter touches are deflections). |

Why rules and not an LLM for the labels: once positions exist, these are a few distance/time thresholds that run in microseconds and are deterministic. An LLM adds about a second per call and can disagree with itself. It is still available on top, for commentary (`--commentary`), and it never decides the label.

- **Teams**: torso crop → grass pixels removed → median colour → k-means with 3 clusters. The two biggest clusters are the teams; the small one (referees, keepers) and far-off colours get no team. Per-track majority vote stabilises it.
- **Distances**: without calibration, metres are estimated from the median player height on screen (≈ 1.8 m), so thresholds survive zoom. For a fixed camera, pass a homography (`GroundMapper.from_points(image_pts, pitch_pts_m)`) for real pitch coordinates.
- **Ball**: detected at 1280 px input (at 640 px a broadcast ball is ~4 px and invisible) with its own low confidence threshold (`--ball-conf`, default 0.05). Ball boxes bypass ByteTrack, which would otherwise drop them as too weak. Candidates must sit on grass and be 3-30% of the median player height, which removes ad-board logos, heads and shoes. The tracker then keeps the most plausible one near the last position, bridges short gaps (≤ 1 s) and rejects physically impossible jumps.

```bash
pip install -e '.[football]'
videoanalyser-football match.mp4 --weights yolo11m.pt \
    --out-video annotated.mp4 --out-vtt events.vtt --out-json events.json
# live / stream: drop stale frames to stay current
videoanalyser-football rtsp://camera/stream --realtime --out-vtt events.vtt
```

`events.vtt` is a standard WebVTT caption file: a web app can show the labels on top of an HTML5 or embedded player, synced to playback time, without re-encoding video.

### Limits to know about

- **Ball detection** is the weak link with COCO weights (`sports ball` is small and blurry in broadcast footage). Football-specific weights with player / goalkeeper / referee / ball classes are much better; class names are mapped automatically.
- **Moving broadcast camera**: positions are in the camera frame, so pans add apparent speed. Thresholds are conservative; camera-motion compensation (optical flow on the pitch) is the next improvement.
- **Latency**: a pass is known only when the receiver controls the ball, so show the video ~1-2 s behind live.
- **Speed**: `yolo11n` on CPU ran ~6 FPS at 1280 px in testing; use a GPU for 10+ FPS in real time.
- **Footage rights**: downloading YouTube videos is against YouTube's terms and match broadcasts are copyrighted. Use your own or licensed clips.

## Live test in the browser

Play a match in any tab (or a window/app), share it with the analyser page, and watch boxes and pass / dribble / interception labels appear on it live.

```bash
pip install -e '.[live]'
videoanalyser-live                       # picks CUDA, then Apple mps, then CPU; bigger model: --weights yolo11m.pt
# open http://localhost:8000 in Chrome or Edge -> "Share a tab" -> pick the match tab
```

**Full frame, every frame (default).** Each frame is searched whole at full resolution (`--search full`, 1280 px), so every player and the ball are found anywhere in the picture and every player's line to the ball can be measured. On NVIDIA GPUs FP16 is used. On a CPU this is slower (about 90 ms a frame with `yolo11n`); if you need more frames per second, `--search window` detects only in a 640 px window that follows the ball (about 2x faster), and `--search focus` adds a whole-frame player pass at 640 px. The "Zoom" checkbox shows that window when one of those modes is on. **FPS = Auto** (default) sends as many frames as the server can analyse, up to 25 per second.

**Delayed view (default 6 s, "Delay s" field).** The page shows the shared video a few seconds late and draws each frame's boxes and each event exactly when the delayed video reaches it, so labels are in sync even when the analysis is slower than real time. The server gets that many seconds of backlog to work through instead of dropping frames, and the quick rules see every analysed frame. Set the delay to 0 for the old live mode (current video, labels slightly behind).

How it works: the page captures the shared tab with `getDisplayMedia`, downsizes each frame (default 960 px, 10 FPS, JPEG 0.7) and sends it over a WebSocket to the local server, which runs the detector, team classifier and possession rules and sends back boxes, ball, holder and new events. The page draws them over the shared video and lists events on the side. Nothing is recorded or stored.

To stay live, the page keeps at most 2 frames in flight and the server keeps only the newest frame (drop-oldest queue of size 1); the side panel shows sent / processed / dropped frames, end-to-end latency and analysis FPS. Measured in a headless Chrome on CPU with `yolo11n` at 640 px: ~9 analysed frames/s, ~120 ms latency.

Tips: share the *tab* (not the whole screen) so the capture is just the video; make the match video fill the tab; keep the analyser page visible in a second window. Team colours are learned over the first seconds ("Teams: learning…"). Screen capture needs `localhost` or HTTPS.

### A bigger model at the same speed

A bigger YOLO model (`yolo11s`, `yolo11m`) finds the ball more reliably, but it costs more per frame. Three things win that time back:

- **FP16 on the GPU** halves the GPU's arithmetic. It is on by default for NVIDIA (`--fp32` turns it off). On Apple mps it is opt-in with `--fp16`, because it changes the faint ball detections the labels depend on; check the labels if you use it.
- **`--batch N`** sends the frames that are already waiting to the GPU in one call, up to N of them. A GPU finishes 2 to 4 frames together faster than one by one. The cost is a little latency, at most (N−1) frame intervals, about 50 ms per extra frame at 20 fps, which the page's delay absorbs.
- **`videoanalyser-bench`** measures it on your own computer, using the same whole-frame detection and tracking as the live server:

```bash
videoanalyser-bench --image my_match_screenshot.png --target-fps 20   # add --fp16 to try FP16 on a Mac
# model          batch  ms/frame     fps  batch wait  meets 20 fps
# ...
# Biggest model at >= 20 fps: yolo11s.pt with batch 2 (...)
# Run: videoanalyser-live --weights yolo11s.pt --batch 2
```

The rules, the labels and everything else stay the same; only the detector changes. Check the Performance panel afterwards: throughput should stay at your target, and latency should stay well below the delay.

### Performance panel

The side panel's "Performance" section updates every second. Click its title to fold it away; while it is folded, the page doesn't redraw it.

- **System**: CPU of this app and of the whole machine, the app's memory, the machine's memory, and the GPU's memory, cache and load. Each shows now, average and max. A separate thread samples these with `psutil` once a second, so measuring never runs in the analysis loop. On a Mac with Apple GPU (mps), macOS reports GPU memory but not GPU load, since load needs `sudo powermetrics`.
- **Speed**: throughput in analysed frames per second, and latency from a frame arriving to its result being sent. Each shows now, average and max.
- **Time per frame, server**: JPEG decode, detection, camera pan, teams, ball filters and tracker, event rules, and building the message.
- **Time per frame, this page**: capture to JPEG ready, then drawing the lines, boxes, box labels, ball circle and the whole overlay.
- **Where the frames are**:
  - waiting in the server queue (and its capacity), and being analysed;
  - sent with no answer back yet;
  - kept in browser memory for the delayed view;
  - results and events waiting for the delayed video;
  - received, analysed and dropped counts;
  - ball candidates found and kept;
  - server threads and the page's JavaScript heap.
- **How things are found now**: detector, device, search mode, ball filters, team method, camera compensation and event rules.
- **This computer**: OS, CPU model, cores, RAM, GPU, and the Python, torch and ultralytics versions.

### RT-DETR, quantized to FP16 (`--detector rtdetr`)

[RT-DETR](https://docs.ultralytics.com/models/rtdetr/) (Baidu's real-time detection transformer) runs through the same ultralytics package, so nothing new to install. Ball, teams, lines and the pass / dribble / interception labels use exactly the same rules as with YOLO.

```bash
videoanalyser-live --detector rtdetr                 # rtdetr-l.pt at 640 px, FP16 on the Apple GPU (mps)
videoanalyser-live --detector rtdetr --fp32          # full precision
videoanalyser-live --detector rtdetr --weights rtdetr-x.pt
videoanalyser-bench --weights yolo11n.pt rtdetr-l.pt --batch 1 --fp16   # compare on your machine
```

What changes with RT-DETR:

- It runs at 640 px, the size it was trained at. It still finds a distant ball there.
- It is confident about the real ball (about 0.7) and unsure about ball-like objects in the stadium (0.3 or less), so the ball threshold is 0.4 instead of 0.05 (`--ball-conf` to change).
- It is quantized to FP16 on mps by default. INT8 (ONNX dynamic quantization) lost every detection and was not faster, and CoreML export does not work with torch 2.15, so FP16 is the quantization that works on a Mac.
- It is much heavier than yolo11n: on a 4-core CPU, rtdetr-l at 640 takes about 4.4 times as long per frame as yolo11n at 1280 (429 ms vs 98 ms). Expect a lower frame rate than yolo11n on a MacBook Air; check with `videoanalyser-bench`.

#### Delayed view with keyframes (`--keyframe-every`)

RT-DETR can't keep up with 20 frames a second on a laptop, but with the video shown a few seconds late it doesn't have to see every frame:

```bash
videoanalyser-live --detector rtdetr --keyframe-every 3                          # open http://localhost:8000/?delay=12
videoanalyser-live --detector rtdetr --keyframe-every 3 --fill-weights yolo11n.pt  # yolo11n on every frame too
```

- RT-DETR runs on every 3rd frame (the keyframes).
- The frames between wait for the next keyframe and are then filled in from both sides: each player's box moves in a straight line between its two keyframe positions (matched by tracker id), and so does the ball, if the jump between them is physically possible.
- Lines and pass / dribble / interception labels are drawn on every frame with the same rules, from the filled-in positions.
- With `--fill-weights yolo11n.pt`, yolo11n also runs on every frame: players come from it, and between keyframes the ball takes yolo11n's real position when it lies on the RT-DETR path. RT-DETR wins on the ball whenever they disagree. This costs a yolo11n pass per frame on top.
- Set the page's Delay to about 12 s (the `?delay=12` address does it). If the status bar warns that analysis is slower than the delay, use `--keyframe-every 4`.

### More accurate detection: RF-DETR (`--detector rfdetr`)

Because the page shows the video a few seconds late, the server has time for a slower but more accurate detector. [RF-DETR](https://github.com/roboflow/rf-detr) (Roboflow, Apache 2.0) is a detection transformer that does better than YOLO on small objects, like a distant ball:

```bash
pip install -e '.[live,rfdetr]'
videoanalyser-live --detector rfdetr                       # RF-DETR Medium, COCO weights (person + sports ball)
videoanalyser-live --detector rfdetr --rfdetr-size large   # more accurate, slower
videoanalyser-live --detector rfdetr --weights football.pth  # a fine-tuned checkpoint (player/goalkeeper/referee/ball)
```

It searches the whole frame every frame. Players are tracked with the same ByteTrack as YOLO. Use a GPU: on a CPU it analyses only a few frames per second. If the "Analysis lag" stat goes above the delay, increase the delay or use a smaller size. The weights are downloaded from Roboflow the first time you use it.

### Finding the right ball

Stadiums are full of ball-like things: heads in the crowd, lights, logos on ad boards. A ball candidate from the detector is only used when all of these hold:

- It is **on the pitch**. Each frame the biggest grass-green area, with players and lines filled in, is taken as the pitch. The crowd, the stands and the ad boards fall outside it, while a ball on the touchline still counts.
- It has grass around it, and its size fits a ball next to the players.
- Once the ball is followed, a candidate that would need a jump faster than 40 m/s is ignored. (`BallTracker(confirm_frames=2)` can also require a new ball to be seen in 2 frames in a row; it is off by default because it delays labels.)

### Default rules: the shortest line to the ball (`--rules nearest`)

In every frame a line goes from each player's feet to the ball, and its length is measured in metres on the pitch (camera pan removed). The page draws the lines in each player's team colour (the "Lines" checkbox); the shortest one is thick, with its length.

- **Interception**: the shortest line now belongs to a player of the other team than the player who had it over the previous frames.
- **Dribble**: the shortest line belongs to the same player as in the previous frame and is almost 0 (at most 1 m), and the ball moves with them (over the last second the ball moved at least 1 m and the player at least 0.5 m). Standing on the ball, or a ball rolling into a still player's feet, is not a dribble.
- **Pass**: otherwise, when the shortest line moves to another player of the same team.

A new player must have the shortest line for 2 frames in a row, and that line must be at most 3 m (while the ball is in the air, the nearest player is not receiving it). This keeps one-frame detection noise from creating events. A new track ID right where the previous player was counts as the same player. Every frame, the box of the player with the shortest line gets a label: DRIBBLE while the shortest line stays with the same player, PASS when it just moved to a line of the same colour, INTERCEPTION when it just moved to a line of the other colour. PASS and INTERCEPTION stay for 1 s (`label_hold_s`) so they can be seen, then the box shows DRIBBLE while that player keeps the ball. No label while the ball is in the air (no line within 3 m). The event list on the side still logs dribbles only when the ball moves with the player. The thresholds are in `NearestThresholds` in `football/config.py`. `--rules quick` brings back the previous rules.

### Let an LLM decide the events (`--rules llm`)

Instead of the built-in rules, an LLM can decide pass / dribble / interception from the numbers:

```bash
# any OpenAI-compatible server, e.g. vLLM on port 8001 (the page uses 8000):
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8001
videoanalyser-live --rules llm --llm-base-url http://localhost:8001/v1 --llm-model Qwen/Qwen2.5-7B-Instruct
# Ollama: --llm-base-url http://localhost:11434/v1 --llm-model qwen2.5:7b
# OpenAI: OPENAI_API_KEY=... --llm-base-url https://api.openai.com/v1 --llm-model gpt-4o-mini
```

Every frame is searched in full (`--search full`, the default), so every player and the ball are found anywhere in the picture. For each analysed frame the server keeps one line of numbers: the time, the ball position, the player nearest the ball and that distance, then every player near the ball as `#id team (x, y)`. Positions are in metres on the pitch, with camera pan removed. Every 2 s (`--llm-every`) the last 2.5 s (`--llm-window`) of lines, at 5 per second (`--llm-fps`), go to the LLM together with who had the ball before. It answers with JSON events, for example:

```
t=4.40 ball=(14.2,9.0) near=#1 0.6m #1A(14.8,9.0) #2A(22.0,9.1) #5B(30.4,8.8) ...
-> {"events": [{"kind": "pass", "t": 4.6, "from_id": 1, "to_id": 2}]}
```

The server checks the answer before showing it: player ids must exist in the data, and pass versus interception follows the teams in the data. An event repeated in overlapping windows is shown once. The LLM runs in the background, so its answer time (shown as "LLM answer time") only needs to fit in the page's delay. Keep the delay at least the window plus the answer time, for example 6 s for a 1-3 s answer. A prompt is about 1,500 tokens. Only numbers are sent to the LLM, never images.
