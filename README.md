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

- a window a quarter of the frame wide (320 px of 1280), centred where the ball's path says it is now, is enlarged 2x to 640 px and searched for the ball (min confidence 0.25);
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

The bar under the header picks what is drawn on the video. Switch at any time; the next frame uses it, and the choice is remembered in the browser.

| Button | What it draws |
| --- | --- |
| Ball lines | a line from every player to the ball; the shortest is thick |
| Duels | around the player on the ball: a dashed 6 m circle, lines to team-mates and opponents in it, and a label: **1 v 1**, **2 v 1** (overload, green), **1 v 2** (outnumbered, orange), **Free** (nobody within 6 m), or **Boxed in by 4** when 4+ opponents within 10 m surround him (red box through them). Opponents running at him faster than 1.5 m/s get an arrow and count as pressing |
| Team shape | each team's area (outline of its outfield players in view), length x width in metres and compact / balanced / stretched |
| Formation | each team's lines from own goal forward (players split at gaps of 4 m or more), named 4-4-2, 4-3-3, ... when 7+ outfield players are in view |
| Back line | each team's back line (dashed) and a vertical line through its last defender |
| Possession | share of time each team has had the ball |

Limits: everything is about the players in view, and a broadcast camera rarely shows a whole team, so a formation is often partial. Which way a team attacks is learned from which side of the other team it stands, over about 10 s; until then lines are drawn but not named. Distances come from player height with camera pan removed, so they are approximate, and across-the-pitch distances come out too short because the camera looks at the pitch at an angle. People off the pitch whose shirt matches a team can join its shape.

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
