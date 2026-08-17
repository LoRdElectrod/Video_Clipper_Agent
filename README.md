# Video Clipper Agent

An agent that takes a video file and a target transcript phrase, then finds where that
phrase occurs and cuts a clip at that point. The core engineering problem isn't the
video cutting — it's what happens when the agent's preferred sources for finding that
location aren't available. Rather than failing or guessing silently, it degrades
through a chain of progressively less reliable methods, logging every attempt, every
failure, and the confidence behind its final choice.

## How it works

The agent tries up to four methods, in priority order, to locate the target phrase in
the video:

1. **External STT (AssemblyAI)** — uploads the audio, transcribes it via a cloud API,
   fuzzy-matches the target phrase against the returned word-level timestamps.
2. **Local Whisper (`faster-whisper`)** — same matching approach, but runs entirely
   on-device. Used when the external API is unavailable (no key, network failure,
   timeout, etc).
3. **Silence detection** — if no transcript source is available at all, finds the
   longest silence gap in the audio and treats it as a plausible sentence/word
   boundary. This is a structural guess, not a verified match — it has no idea what
   words surround the gap.
4. **Scene detection** — last resort for when even the audio signal isn't usable.
   Finds visual scene changes and picks the one closest to the video's midpoint, since
   there's no way to know where the target content actually is at this point.

Each method returns a confidence score. Methods 1–2 can verify they found the right
words (fuzzy match score against the target transcript), so they can reach high
confidence. Methods 3–4 are unverified heuristics and are capped accordingly — silence
detection tops out at 0.6, scene detection is fixed at 0.25. The agent stops as soon as
a result clears an acceptance threshold (0.7); otherwise it keeps trying weaker
fallbacks and returns the best result found across all of them. If every method fails,
it returns a clear "no cut point found" result rather than crashing or guessing.

Every attempt — successful or not — is recorded with its method, success/failure,
confidence, and a human-readable reason. Nothing fails silently.

## Setup

Requires Python 3.10+ and `ffmpeg` installed and available on your system PATH.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Create a `.env` file in the project root with an AssemblyAI API key (free tier works
fine):

```
ASSEMBLYAI_API_KEY=your_key_here
```

If this is missing, the agent doesn't crash — it logs that external STT is
unavailable and falls back to local Whisper automatically.

## Usage

```bash
python -m src.cli <video_path> "<target transcript phrase>" --output clip.mp4
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--output` | `output_clip.mp4` | Path for the resulting clip |
| `--duration` | `15.0` | Length of the output clip in seconds |
| `--log-path` | `decision_log.json` | Where the full decision log is written |
| `--disable` | none | Force-disable a source, e.g. `--disable external_stt`. Repeatable. |

The `--disable` flag exists specifically to demonstrate the fallback chain on demand —
you can force any combination of sources to fail without touching your API key or
network, which is how the degradation behavior is verified and demoed.

Example — forcing both STT sources off to observe silence/scene detection fire:

```bash
python -m src.cli demo/sample.mp4 "the weather today is sunny" \
  --output clip.mp4 --disable external_stt --disable local_whisper
```

Every run prints a decision trail table to the console and writes the full structured
log to `decision_log.json`.

## Running tests

```bash
pytest -v
```

Covers the agent's decision policy (stopping at high confidence, escalating past low
confidence, keeping the best result across attempts, handling total failure without
raising) and the transcript alignment logic.

## Design decisions worth knowing

- **Acceptance threshold is 0.7.** This number isn't arbitrary — it's set above the
  maximum confidence either heuristic fallback can produce (0.6 and 0.25), so only a
  verified transcript match can ever satisfy it outright. The threshold itself encodes
  the priority ordering between verified and unverified sources.
- **The agent doesn't stop at the first success.** It keeps the best-confidence result
  seen so far and only stops early once a result clears the threshold. A low-confidence
  match from a high-priority source doesn't automatically win over a stronger match
  found later.
- **Providers never raise.** Every provider is required to catch its own failures and
  return a result object with `success=False` and a reason, rather than letting
  exceptions escape. This is enforced by a test, not just a convention — the agent
  layer contains no per-provider error handling because it shouldn't need any.
- **Confidence scoring reflects what's actually verifiable.** STT-based methods score
  by transcript match quality because they can check their own answer. Silence
  detection scales mildly with gap duration but is capped, because a long pause is
  still just a guess about *where*, not *what*. Scene detection is a flat low score
  because a visual cut has no relationship to speech content at all.

## Known limitations

- Only the **start** of the target phrase is located; the clip is cut as a
  fixed-duration window (default 15s) from that point rather than finding where the
  phrase actually ends.
- Matching is done via a sliding window sized to the target phrase's word count —
  works well for short, distinctive phrases, but isn't robust to phrases with heavy
  repetition or very common words.
- Video cutting re-encodes rather than stream-copying, trading speed for exact
  timestamp accuracy — fine for short clips, would need reconsidering for longer
  source videos.
- No handling yet for videos with no audio track at all reaching the STT providers
  gracefully (they'd fail on file read rather than a clean "no audio track" reason).

## What I'd do next with more time

- **Proper end-boundary detection** — right now the agent finds where the phrase
  *starts* and cuts a fixed window forward. The natural next step is finding where the
  matched phrase actually *ends* in the transcript (straightforward for the STT-based
  methods, since word-level end timestamps are already available) and cutting exactly
  there instead of using a fixed duration.
- A confidence-weighted blend when multiple sources succeed, instead of picking a
  single winner outright.
- Batch mode — clip multiple target phrases from the same video in one run without
  re-transcribing.
- A minimal web UI (the brief allows CLI or web) for drag-and-drop use without the
  terminal.
- Better silence detection tuning — adaptive threshold based on the audio's own noise
  floor rather than a fixed dB cutoff.
