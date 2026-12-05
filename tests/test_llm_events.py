"""LLM-decided events, with a fake LLM (no model is downloaded or called)."""

import asyncio
import json
import re
import struct

import httpx
import pytest

from videoanalyser.backends.base import VLMResult
from videoanalyser.backends.openai_compat import OpenAICompatibleBackend
from videoanalyser.football.events import EventKind, PlayerPos
from videoanalyser.football.llm_events import LLMEventDetector, _Frame


class ScriptedLLM:
    """Pretends to be an LLM: reads the frame lines and applies the same rules a model would be asked to."""

    def __init__(self):
        self.prompts = []

    async def chat(self, messages, max_tokens, json_mode=False):
        user = messages[-1]["content"]
        self.prompts.append(user)
        owners = []  # (t, id, team)
        for line in user.splitlines():
            m = re.match(r"t=([\d.]+) ball=\(.*?\) near=#(\d+) ([\d.]+)m", line)
            if m and float(m.group(3)) <= 2.0:
                team = re.search(rf"#{m.group(2)}([AB])\(", line)
                owners.append((float(m.group(1)), int(m.group(2)), team.group(1) if team else None))
        events = []
        for (t0, a, ta), (t1, b, tb) in zip(owners, owners[1:]):
            if a != b and ta and tb:
                events.append({"kind": "pass" if ta == tb else "interception", "t": t1, "from_id": a, "to_id": b})
        return VLMResult(json.dumps({"events": events}), 100, 20)


def frames(spec):
    """spec: list of (t, ball(x,y), {id: (team, x, y)})."""
    return [_Frame(t, b, [PlayerPos(i, team, (x, y)) for i, (team, x, y) in ps.items()]) for t, b, ps in spec]


def test_batches_follow_window_and_stride():
    det = LLMEventDetector(ScriptedLLM(), window_s=2.5, stride_s=2.0, llm_fps=5)
    due = [t / 25 for t in range(0, 25 * 7) if det.add(t / 25, [PlayerPos(1, "A", (0, 0))], None)]
    assert due == pytest.approx([2.5, 4.5, 6.5], abs=0.04)  # first frame at or after each due time
    det2 = LLMEventDetector(ScriptedLLM(), window_s=2.5, stride_s=2.0, llm_fps=5)
    batch = None
    for t in range(0, 25 * 3):
        batch = det2.add(t / 25, [], None) or batch
    assert len(batch) == 12 and all(b.t - a.t == pytest.approx(0.2) for a, b in zip(batch, batch[1:]))  # 5 fps from 25


def test_prompt_has_positions_and_nearest_player():
    det = LLMEventDetector(ScriptedLLM())
    msgs = det.build_messages(frames([(1.0, (10.0, 5.0), {7: ("A", 10.5, 5.0), 9: ("B", 20.0, 5.0)})]))
    assert msgs[0]["role"] == "system" and "interception" in msgs[0]["content"]
    assert "t=1.00 ball=(10.0,5.0) near=#7 0.5m #7A(10.5,5.0) #9B(20.0,5.0)" in msgs[1]["content"]


def test_parse_validates_ids_fixes_kinds_and_tolerates_fences():
    det = LLMEventDetector(ScriptedLLM())
    batch = frames([(0.0, (0, 0), {1: ("A", 0, 0), 2: ("A", 10, 0), 5: ("B", 20, 0)}),
                    (1.0, (10, 0), {1: ("A", 0, 0), 2: ("A", 10, 0), 5: ("B", 20, 0)})])
    reply = """```json
    {"events": [{"kind": "interception", "t": 0.8, "from_id": 1, "to_id": 2},
                {"kind": "pass", "t": 0.9, "from_id": 2, "to_id": 5},
                {"kind": "pass", "t": 0.9, "from_id": 1, "to_id": 99},
                {"kind": "dribble", "t": 5, "from_id": 2},
                {"kind": "tackle", "from_id": 1, "to_id": 2}]}
    ```"""
    ev = det.parse(reply, batch)
    assert [(e.kind, e.from_id, e.to_id) for e in ev] == [
        (EventKind.PASS, 1, 2), (EventKind.INTERCEPTION, 2, 5), (EventKind.DRIBBLE, 2, 2)]
    assert ev[0].distance_m == pytest.approx(10) and ev[2].t == 1.0  # t clamped to the batch
    assert det.parse("sorry, I cannot", batch) == []


def test_overlapping_windows_do_not_repeat_events():
    det = LLMEventDetector(ScriptedLLM())
    batch = frames([(0.0, (0, 0), {1: ("A", 0, 0), 2: ("A", 10, 0)}), (1.0, (10, 0), {1: ("A", 0, 0), 2: ("A", 10, 0)})])
    reply = VLMResult('{"events": [{"kind": "pass", "t": 1.0, "from_id": 1, "to_id": 2}]}', 1, 1)

    class Fixed:
        async def chat(self, *a, **k):
            return reply

    det.backend = Fixed()
    assert len(asyncio.run(det.decide(batch))) == 1
    assert asyncio.run(det.decide(batch)) == []


def test_backend_chat_sends_json_mode_and_retries_without_it():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "unsupported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"events": []}'}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 3}})

    async def go():
        client = httpx.AsyncClient(base_url="http://x/v1", transport=httpx.MockTransport(handler))
        b = OpenAICompatibleBackend(client=client)
        return await b.chat([{"role": "user", "content": "hi"}], 50, json_mode=True)

    r = asyncio.run(go())
    assert r.text == '{"events": []}' and seen == [True, False]


fastapi = pytest.importorskip("fastapi")


def test_live_llm_mode_sends_llm_events():
    from fastapi.testclient import TestClient
    from football_sim import FPS, SimDetector
    from test_live import message

    from videoanalyser.football.config import FootballConfig
    from videoanalyser.football.live import create_app

    llm = ScriptedLLM()
    app = create_app(SimDetector, FootballConfig(team_warmup_samples=40, rules="llm"),
                     lambda: LLMEventDetector(llm, window_s=2.5, stride_s=2.0))
    results, events = [], []
    with TestClient(app).websocket_connect("/ws") as ws:
        for i in range(8 * FPS):
            ws.send_bytes(message(i / FPS))
            while True:
                r = ws.receive_json()
                if r["type"] == "events":
                    events += r["events"]
                    assert r["llm_ms"] >= 0 and len(r["window"]) == 2
                    continue
                results.append(r)
                break
        ws.send_bytes(message(8.0))  # flush: the last LLM answer arrives before or after this result
        for _ in range(3):
            r = ws.receive_json()
            if r["type"] == "events":
                events += r["events"]
            else:
                break
    assert all(r["type"] == "result" and r["events"] == [] for r in results)  # rules don't emit in llm mode
    assert llm.prompts and "#1A(" in llm.prompts[-1]
    kinds = [(e["kind"], e["from_id"], e["to_id"]) for e in events]
    assert ("pass", 1, 2) in kinds and ("interception", 2, 5) in kinds
