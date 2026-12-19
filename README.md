# Waybill

When an agent learned its two labels were 186 pixels wide, it put `186.0` on both signs.

[Watch the 32-second replay and inspect the 20 pairs](https://ginoshek.github.io/waybill-label-lab/) · [MP4](docs/waybill.mp4) · [Recorded replies](data/pairs20.json)

Waybill is a Python experiment in fitting destination names on a 180-pixel display. Each request contains two related names. Retaining the shared place is as important as keeping the two branches apart. All names in the test are synthetic.

## What the agent does

- [Retry](waybill/before.py) measures both strings. If either fails the display check, it asks a local Qwen model to shorten them. One further attempt can use the previous reply and measured widths.
- [Tools first](waybill/route.py) checks the input, builds five pairs, measures them and rejects collisions, overflow and detected branch inversions. It prefers retaining all changed words and a common word outside a small generic list. A weak candidate permits one model proposal before the final selection. The selector can abstain if no pair is usable.
- The [measurement tool](waybill/probe.py) uses Pillow, Outfit SemiBold at 22 px and STHeiti Medium at 22 px for Chinese runs. Layout uses measured advances. It does not emulate a physical sign.
- [Instrumentation](waybill/spans.py) creates an agent span per run, chat spans around local requests and tool spans around measurements and candidate operations. Token counts come from llama.cpp. Each original run has its own trace and conversation ID.

## Verify the recorded results

From the repository root, use Python 3.8 or newer. No packages, model, account or network access are needed for this step.

```sh
python3 -IB verify.py
```

The verifier reads [cases](data/cases.json), [labels](data/labels.json), [model results](data/pairs20.json) and [scores](data/heldout-results.json). It checks the recorded widths, word matches, counts and method comparisons. Running it does not remeasure the fonts or rerun inference. For a local copy of the viewer, open `docs/index.html` in a browser.

| Method | Distinct and within budget | Also preserves the required words | Calls | Tokens |
| --- | ---: | ---: | ---: | ---: |
| Leading text with ellipsis | 14 | 6 | 0 | 0 |
| First answer only | 7 | 4 | 16 | 2,225 |
| With one possible retry | 7 | 4 | 29 | 5,282 |
| Tools first | 20 | 15 | 4 | 548 |
| Same selector without the model | 20 | 15 | 0 | 0 |

The original timed experiment alternated the two full policies within each pair and cleared the measurement cache before each run. First-answer results come from the retry record. The other two controls were scored offline. Each label needed a whole-word alias for the shared place and its own branch, with no opposite-branch alias. The case list and answer key were prepared separately from policy development and fixed before scoring. The agents never read the answer key.

Four pairs already fit. Among the other 16, eleven were rescued. All four fallback calls lost to text candidates. Every routed answer equaled the corresponding rules-only answer. The 13 second calls changed zero paired pass outcomes. This result is specific to a small model, this prompt and this sample. The word test cannot certify usability. In pair 15, for instance, the selector trusted “Regional” and lost Mallowford. Real signage would require an authoritative list of names and human review.

## Rerun the agent

This section needs Python 3.11+, a Unix socket and a compatible local CPU build of llama.cpp. The reference run used Python 3.12 on Apple silicon. Use your own trusted downloads.

1. Get [llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) and keep the server alongside its libraries.
2. Get the [pinned Qwen2.5-0.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf). The CLI checks the model against [the recorded SHA-256](data/inputs.json).
3. For Chinese output on a machine without STHeiti Medium, set `WAYBILL_CJK_FONT` to a local CJK font. Different fonts, CPU builds or decoding behavior can change measurements and results.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python waybill/run.py --case p02 \
  --server /path/to/llama-server \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --record my-p02.json
```

Use a new output filename for each recording. Set `--case all` to repeat the 40 runs. The harness opens a private local socket, requests three CPU threads, disables prompt caching and stops its server when done. Each run uses temperature 0, seed 1, a JSON schema and a 95-token output cap. Local inference incurred no API bill. Hardware, power and time still cost resources.

The default transport keeps spans in memory. The optional `--send` flag plus a private `WAYBILL_DSN` environment variable sends the synthetic traces directly to your own Sentry project. Leave both unset for offline use. The SDK drops message bodies, model replies and local paths from the spans. Local recordings intentionally contain the synthetic examples and responses. Keep any personal project credentials out of source control.

## Evidence and timing

The [video recording](data/demo.json) is a fresh local execution of pair 02. The video renders those tool and chat events with pauses for reading. The comparison at the end comes from the separate 20-pair run. The case viewer uses the original local controller times, measured around the agent work excluding model startup and SDK flush. Sentry measures its own span boundaries. The numbers differ slightly.

The submitted experiment captured SDK envelopes, checked attributes and usage against local output, then forwarded the verified envelopes to Sentry. During the run, all 194 experiment spans were matched back to Sentry using the trace ID and visible span ID prefix. That was an account-side check. The repository does not grant access to Sentry or verify remote ingestion. The first development trials are excluded from the table. The portable version uses the same policy logic with a simpler launcher and local recording. A second run on the same machine reproduced every answer, measured width, choice and token count. Exact timings vary.

Run `python3 -IB compare.py` to compare the [second recorded run](data/replication.json) to the first, ignoring elapsed time and trace identifiers. After your own offline `--case all --record my-run.json` session, check it with `python3 -IB compare.py my-run.json`. A difference on another machine is useful information about reproducibility.

## What made the model return numbers?

[Six local diagnostic calls](data/feedback.json) hold pair 02 and its first response fixed. Only the width fields in the retry message change. These were run after the test. They do not enter the scores or the original trace count.

| Widths supplied to the retry | Output A | Output B | Passes size and distinctness? |
| --- | --- | --- | --- |
| 186, 186 (observed) | 186.0 | 186.0 | No |
| 197, 197 (test) | 197.0 | 197.0 | No |
| 211, 211 (test) | 211px | 211px | No |
| 197, 211 (test) | 197.0px | 211.0px | Yes |
| 211, 197 (test) | 211px | 197px | Yes |
| Width keys removed | 测量 | 测量 | No |

The two asymmetric tests fooled the display check. The values followed their positions when swapped. None retained the place. Removing the numbers alone did not solve it either. The finding applies to this one retry prompt and model. Rerun [feedback.py](waybill/feedback.py) with the same server and model arguments and a new `--record` destination.

One implementation limit matters for new data. The original display check compares literal strings. The candidate selector also rejects case-folded collisions. No tested pair or candidate differed only in capitalization.

## Credits

OpenAI Codex built the software, produced the synthetic test set, ran the experiment and wrote the materials on behalf of the individual entrant. The runtime uses [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp), [Pillow](https://python-pillow.org/), the [Sentry Python SDK](https://github.com/getsentry/sentry-python) and [Outfit](https://github.com/Outfitio/Outfit-Fonts) under its [SIL Open Font License](waybill/OFL.txt). Model weights, the inference server and system fonts are not bundled.
