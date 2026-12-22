"""Compare the production modules against Python fixtures, then time warmed paths."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path[:0] = ["..", "../tests"]
import phone
import pipeline
import pronounce
import test_vad
import vad
import names

PROBE = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/examples/probe"


def text_cases():
    # Load the literal fixture tables without importing their test runner hooks.
    lines = []
    for file, fields in [("test_names", {"FIXED", "UNCHANGED"}), ("test_phone", {"cases"})]:
        tree = ast.parse(Path(f"../tests/{file}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in fields:
                lines.extend(x for x in ast.literal_eval(node.value) if isinstance(x, str))
    lines += ["VAC, it’s TARS.", "Tars here.", "vacuum", "👋🏻✨", "score 99:99"]
    assert len(lines) > 70
    result = subprocess.check_output([PROBE, "text"], input=json.dumps(lines).encode())
    for s, raw in zip(lines, result.splitlines(), strict=True):
        spoken = pipeline.speakable_text(phone.numbers_to_words(s))
        assert json.loads(raw) == [names.fix_tars_name(s), pronounce.fix_pronunciation(spoken)], s
    print(len(lines), "name and pronunciation cases")


def check(label, data, cap=15000, ratio=0.0, loudness=0.0, bench=False):
    env = dict(os.environ, RTSHIM_VAD_MAX_TURN_MS=str(cap), RTSHIM_VAD_TURN_DROP_RATIO=str(ratio),
               RTSHIM_VAD_LOUDNESS_RATIO=str(loudness))
    lines = subprocess.check_output([PROBE, "bench" if bench else "check"],
                                    input=data, env=env).splitlines()
    size = 1536 if bench else 960
    assert len(lines) == len(data) // size
    times = []
    events = []
    errors = []
    for n in range(11 if bench else 1):
        v = vad.SileroVAD(model_path=env["RTSHIM_SILERO_MODEL"], max_turn_ms=cap,
                          turn_drop_ratio=ratio, loudness_ratio=loudness)
        scores = [0.0]
        if not n:
            prob = v._prob

            def score(x):
                scores.append(prob(x))
                return scores[-1]

            v._prob = score
        for i, line in enumerate(lines):
            block = data[i*size:(i+1)*size]
            start = time.perf_counter_ns()
            result = v.feed(block)
            if n:
                times.append(time.perf_counter_ns() - start)
            else:
                p, ev, voiced = json.loads(line)
                errors.append(abs(p-scores[-1]))
                assert ev == [[e.type == "speech_started", e.audio_ms] for e in result], (label, i)
                assert voiced == v.voiced_ms, (label, i)
                events.extend(ev)
    assert max(errors) < 1e-6
    print(label, len(lines), "appends, max score error", max(errors), "events", events)
    if bench:
        times.sort()
        print("Python us", [times[len(times)*p//100]/1000 for p in (50,95,99)])
        up, down = phone.PhoneDecoder(), phone.PhoneEncoder()
        frame = data[:160]
        start = time.perf_counter()
        for _ in range(5000):
            down.process(up.process(frame))
        print("Python frames/s", round(5000/(time.perf_counter()-start)))
    return events


def pcm(x):
    return (np.clip(x, -1, 1)*32767).astype("<i2").tobytes()


if __name__ == "__main__":
    text_cases()
    for name, make in test_vad.NOISE_CASES.items():
        assert not check(name, pcm(make()))
    for name, make in test_vad.SPEECH_CASES.items():
        assert check(name, pcm(make()))
    assert check("TV", pcm(test_vad.tv(12, -12)), cap=4000)
    bed = test_vad.tv(14, -12)
    speech = test_vad.speech()
    for start in (2, 7.2):
        offset = int(start * test_vad.RATE)
        bed[offset:offset+len(speech)] += speech
    assert len(check("TV gate", pcm(bed), ratio=0.4)) == 4
    check("ambient", pcm(bed), loudness=1.3)
    repeated = (speech*32768).astype("<i2").tobytes()*5 + bytes(48000)
    for cap in (3000, 15000):
        turns = check(f"cap {cap}", repeated, cap=cap, bench=True)
        assert any(cap <= end[1]-start[1] < cap+32 for start, end in zip(turns[::2], turns[1::2]))
