"""Measure the installed voices on fixed sentences. Print gain recommendations only."""
import argparse
import json
import math
import re
import subprocess
import time
from statistics import mean
from urllib.request import Request, urlopen

import numpy as np

PHRASES = (
    "The living room lights are on and the temperature is seventy two degrees.",
    "Your timer will finish in about ten minutes.",
    "The weather should be clear tomorrow morning.",
)


def measure(base, name, profile, phrase):
    body = dict(model="breeze-tts-2", voice=name, input=phrase, response_format="pcm", stream=True)
    if profile:
        body["profile"] = profile
    req = Request(base + "/v1/audio/speech", json.dumps(body).encode(), {"Content-Type":"application/json"})
    start = time.monotonic()
    with urlopen(req, timeout=30) as response:
        first = response.read(2)
        elapsed = time.monotonic() - start
        raw = first + response.read()
    samples = np.frombuffer(raw, dtype="<i2").astype(float)
    if len(samples) < 12000 or not np.any(samples):
        raise ValueError("short or silent synthesis")
    peak = 20 * math.log10(np.max(np.abs(samples)) / 32768)
    report = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-f", "s16le", "-ar", "24000", "-ac", "1",
                             "-i", "-", "-af", "ebur128", "-f", "null", "-"],
                            input=raw, capture_output=True, check=True, timeout=10).stderr.decode()
    lufs = float(re.findall(r"I:\s*(-?[\d.]+) LUFS", report)[-1])
    return lufs, peak, elapsed*1000


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("names", nargs="+")
    args.add_argument("--base", default="http://localhost:5051")
    args.add_argument("--watcher", action="store_true")
    options = args.parse_args()
    for name in options.names:
        for profile in ([None, "small_speaker"] if options.watcher else [None]):
            rows = [measure(options.base, name, profile, phrase) for phrase in PHRASES]
            loudness = mean(row[0] for row in rows)
            target = -12.5 if profile else -24
            print(json.dumps(dict(voice=name, profile=profile or "plain", lufs=round(loudness, 2),
                                  peak_dbfs=round(max(row[1] for row in rows), 2),
                                  first_ms=round(mean(row[2] for row in rows)),
                                  delta_db=round(target-loudness, 2))), flush=True)


if __name__ == "__main__":
    main()
