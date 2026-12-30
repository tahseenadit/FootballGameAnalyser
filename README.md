# FootballGameAnalyser

Share a football match playing in a browser tab, and see every player's line to the ball and a **pass**, **dribble** or **interception** label on the right player's box, frame by frame.

```bash
pip install -e '.[live]'
videoanalyser-live            # picks CUDA, then Apple mps, then CPU
# open http://localhost:8000 in Chrome or Edge -> "Share a tab" -> pick the match tab
```

## How it works

One small model, **yolo11n**, and one strategy built around the ball being tiny.

### 1. Players: the whole frame at 640 px

Players are big enough at 640 px. ByteTrack keeps the same id on each player from frame to frame.

### 2. The ball: a 2x zoom window on its path

In broadcast footage the ball is 5 to 8 pixels wide at 1280 px. yolo11n scored the real ball 0.17 on one test frame and did not find it at all on another, while a white object on the sideline and things in the ad boards scored about as high. Brightening, gamma, local contrast and sharpening did not help.

Enlarging a small window around the ball 2x did: 0.49 and 0.51 on the same two frames, with everything else in the window at 0.05 or less. (3x enlarges the blur too, and a white spot by a boot started winning.)

So every frame:

- a window a quarter of the frame wide (320 px of 1280), centred where the ball's path says it is now, is enlarged 2x to 640 px and searched for the ball (min confidence 0.1: a blurred ball often scores 0.1-0.25, and the path gate drops what isn't the ball);
- it goes to the model in the same call as the 640 px whole frame for the players.

### 3. The ball's path

- **Seen:** the ball candidate closest to where the path predicts is taken, if it is within 2 m of it. That circle grows by 25 m per second the ball has been missing, so a far-away ball-like thing cannot take over.
- **Not seen:** a stand-in ball keeps moving in the ball's last direction, slowing down, for up to 1 s. The zoom window follows it.
- **Lost (over 1 s):** the pitch is swept with the same 2x zoom. It is cut into window-sized tiles (tiles that are mostly crowd are skipped), and 4 tiles are searched per frame next to the players, so a full sweep takes a few frames. The most confident ball found starts a new path.

Ball candidates must also be on the pitch (the largest grass area), have grass around them and be ball-sized next to the players.

### 4. Lines and labels

A line goes from every player to the ball, in the team's colour, in metres on the pitch with camera pan removed. The shortest line decides the label on that player's box:

- the **same player** keeps the shortest line: **dribble**;
- it moves to **another player of the same colour**: **pass**;
- it moves to **a player of the other colour** whose line is very short (0.5 m or less, right on the ball): **interception**. An opponent who is only the closest player, for example while a pass rolls past them, does not intercept.

A new player must hold the shortest line for 2 frames, be within 3 m of the ball (0.5 m for an opponent) and have a sure team (3 agreeing jersey-colour votes). A pass or interception label stays 1 s, then turns into dribble. Teams are learned from jersey colours (k-means, 2 teams + referees).

## Tactics on the video

The bar under the header picks what is drawn on the video, in the style of broadcast analysis graphics. Switch at any time; the next frame uses it, and the choice is remembered in the browser.

| Button | What it draws |
| --- | --- |
| Players (on) | a ring on the grass under every player in the team's colour; the player on the ball in yellow |
| Duels (on) | only the players in close range of the player on the ball: a dashed 4 m circle on the grass, lines to them, `#number` tags and a label: **1 v 1**, **2 v 1** (overload, green), **1 v 2** (outnumbered, orange), or **Boxed in by 4** when 4+ opponents within 7 m surround him (red box through them). Nobody within 4 m: no duel. Opponents running at him faster than 1.5 m/s get an arrow and count as pressing |
| Team shape | the team without the ball as a see-through white block, the team on the ball as a dashed outline; length x width and compact / balanced / stretched in the corner |
| Structure | thin lines joining each player to the team-mates nearest on the pitch; formation (4-4-2, ...) in the corner when 7+ outfield players are in view |
| Back line | each team's back line (dashed) and its last defender |
| Runs | dashed arrows for players running faster than 4 m/s, to where they will be in 1 s |
| Direction | which way each team attacks |
| Possession | share of time each team has had the ball |
| Ball lines, Boxes | the line from every player to the ball, and the detector's boxes |

Distances on the pitch: the camera looks down at the pitch at an angle, so a metre across the pitch is far fewer pixels than a metre along it. The analyser fits how tall players are against how low in the picture they stand and turns that into metres with a pinhole camera (focal length 1.6 frame widths, `TacticsConfig.focal_frac`). On a Champions League frame the centre circle came out 18.9 m wide and 19.5 m deep (real: 18.3 m). With too few players at different depths it falls back to the flat player-height scale.

Limits: everything is about the players in view, and a broadcast camera rarely shows a whole team, so a formation is often partial. Which way a team attacks is learned from which side of the other team it stands, over about 10 s; until then lines are drawn but not named. People off the pitch whose shirt matches a team can join its shape.

## Game context: two kinds of attention

YOLO finds the boxes. A small attention model (315 k weights, runs on the CPU next to YOLO) reads what they mean. Two buttons draw its answers: **Game context** and **Pass chances**.

| | Attention inside one frame | Attention across frames |
| --- | --- | --- |
| Looks at | every player, the ball and both teams in this frame | the same players and teams in up to 11 frames of the last 20 s, and up to 5 frames of the next 3 s |
| Answers | who has the ball, where the ball is when YOLO misses it, how long and wide each team really is (also the players off screen): compact, balanced or spread wide | phase of play for both teams (build up / high block, create / medium block, finish / low block, transition, ...), formation of the defending team, and for each team-mate of the player on the ball: the chance a pass arrives, the chance it is cut out, and which opponent is in the way |

- **The next 3 s are the frames waiting in the queue.** Boxes are sent at once, as before; the context of a frame follows when the frames behind it are analysed too. With *Delay s* at 5 or more it gets the full 3 s, with less delay fewer frames (delay minus 2 s), and with 0 only the past.
- **Pass chances never use the later frames.** Those show how the pass ended, so the number would not be a chance any more.
- **Player accuracy** is each player's completed / attempted passes so far, as counted by this app. A player the tracker re-numbers starts again at the average.

Trained on [SkillCorner Open Data](https://github.com/SkillCorner/opendata) (MIT licence): broadcast tracking of 20 A-League matches. The numbers are from 4 matches it never saw, with only the players on screen and from the angle of a camera on the halfway line:

| Question | Model | Simple rule |
| --- | --- | --- |
| Will the pass arrive? (chance of ranking a good pass above a failed one; 50% = guessing) | 90% | 86% from distances; SkillCorner's own model 92% |
| Will it be intercepted? (same measure) | 89% | 84% from distances |
| Which team-mate gets the pass | 63% | 33% nearest team-mate |
| Phase of play (9 kinds) | 65%; 61% without the queued frames, 52% from one frame | 42% most common |
| Formation of the defending team (12 kinds) | 43% | 35% always 4-4-2 |
| Team length, average error | 4.3 m | 10.1 m from the players in view |
| Ball not seen: where it is, median error | 3.8 m | 13.4 m centre of the players |
| Ball not seen: who has it | 64% | 2% most central player |

When it says 71% for a pass, 69% of those arrived. What to know:

- **Formation is weak**, so the page says "maybe" and hides it below 40%. In a test through a simulated TV camera, with this app's own distance estimates, it was no better than always answering 4-4-2 (33% against 32%). The camera sees the pitch at an angle that the app cannot measure yet, and part of the team is off screen.
- **Player accuracy hardly changes the pass chances** (90% with or without it): where players stand matters far more than a few passes of history.
- The training matches have clean positions. In the app, boxes, teams and distances are rougher, so expect somewhat lower numbers.

```bash
videoanalyser-live --no-context                                   # without it
videoanalyser-football match.mp4 --out-context context.json       # a video file
git clone https://github.com/SkillCorner/opendata                 # needs Git LFS
videoanalyser-context-train --data opendata/data/matches --work ~/context   # about 1 h on 4 CPU cores; prints the table's numbers
videoanalyser-live --context-weights ~/context/context.pt
```

The code is in `football/context/`: `model.py` (the attentions), `engine.py` (past and queued frames), `data.py` and `train.py`. In the shipped weights the formation part was trained with the camera angle in the data and the rest before that was added; the command trains everything with it.

## Options

```bash
videoanalyser-live --weights yolo11s.pt   # bigger model, same strategy
videoanalyser-live --zoom 2 --ball-conf 0.25 --device mps --fp16
videoanalyser-football match.mp4 --out-video labelled.mp4 --out-json events.json   # a video file
```

The page's **Delay s** field (default 6) shows the video that many seconds late with the labels in sync; 0 shows it live with labels slightly behind. **Zoom** shows the ball window (dashed) and an enlarged copy of it.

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

## Limits

- The zoom only helps where the window is. If the ball is lost for over 1 s, finding it again takes a sweep of a few frames.
- A ball-like thing that stays inside the window (a boot, a sock) could be followed instead of the ball; the confidence floor of 0.25 and the pitch / size checks keep this rare.
- Footage rights: match broadcasts are copyrighted. Use your own or licensed clips.
