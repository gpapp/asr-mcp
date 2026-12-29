# Cohere Transcribe 2.0 vs Whisper spike, and what it did not prove

On 2026-12-13 a throwaway spike outside the server compared CohereLabs
Cohere Transcribe 2.0 against the production-style Whisper backend on the
GTX 1650 (4 GB). No server or container code was changed; the spike
environment and its result files were deleted after the run, so this note
is the surviving record.

**Bottom line:** on supported languages Cohere 2.0 is competitive with
Whisper — the full model (BF16 or Q8_0 GGUF) essentially ties Whisper on
English and is faster — but it is **not a drop-in replacement** and it
**cannot transcribe Hungarian**. Explicit `hu` is rejected; auto-detect on
Hungarian audio silently hallucinates. Whisper remains the only tested
backend that handles Hungarian. If Cohere is ever adopted, it would be as
an English/supported-language route (`EN → Cohere`, `HU → Whisper`), and
the measured English quality gain over Whisper is nil — the case would
have to rest on speed and transcript style, paid for with a new runtime
and a tighter VRAM budget.

Everything that describes how the shipped backends work now lives in
[processing.md](processing.md#transcription). This file records what the
spike measured and why Cohere 2.0 was not integrated.

- [Models and runtimes tested](#models-and-runtimes-tested)
- [8-clip multilingual screen](#8-clip-multilingual-screen)
- [English 50-clip expansion](#english-50-clip-expansion)
- [Hungarian is a hard blocker](#hungarian-is-a-hard-blocker)
- [Speed, size and VRAM](#speed-size-and-vram)
- [Word timestamps](#word-timestamps)
- [STYLE_ANCHOR side finding](#style_anchor-side-finding)
- [Integration implications](#integration-implications)
- [Caveats](#caveats)

---

## Models and runtimes tested

| Leg | Runtime | Weights | Notes |
|---|---|---|---|
| Cohere Nano fp16 / bf16 | Transformers 5.27.1, Python 3.12, torch cu132 | `cohere-transcribe-2.0-nano`, 456M params, 0.93 GB | `transcript_mode="clean"`, explicit language |
| Cohere full bf16 | Transformers, same env | `cohere-transcribe-2.0`, 2B params, 4.31 GB | Barely fits / partially offloads on 4 GB |
| Cohere full Q8_0 | `handy-computer/cohere-transcribe-2.0-gguf` via a CUDA build of `transcribe.cpp` (sm75) | Q8_0 GGUF, 2.35 GB | Q6_K (1.84 GB) exists but was not tested; Q8_0 chosen because transcribe.cpp advises Q8_0+ when word timing matters |
| Whisper (production-like) | faster-whisper 1.2.1, large-v3-turbo `int8_float16`, beam 5, `vad_filter=True` | local production model dir | Legs with no `initial_prompt`, a truncated anchor, and the full production `STYLE_ANCHOR` (`asr_mcp/transcribers/whisper.py:36`) |

Not viable in the spike environment: bitsandbytes 8-bit full model loaded
(3072 MiB peak) but every clip failed in the 8-bit matmul (`cublasLt`
status 15 on sm75 with torch 2.15.0+cu132).

There is **no q6/q8 ONNX** to drop into the existing `cohere` backend: the
official ONNX repo ships fp32 and q4/q4f16 encoder/decoder only, and the
server's current `cohere` backend is the older
`cohere-transcribe-03-2026` ONNX model, which is incompatible with 2.0
weights. The GGUF weights require the transcribe.cpp (or CrispASR)
runtime — a sidecar process, not an ONNX session. The two GGUF dialects
are not interchangeable with each other.

WER normalization for all legs: lowercase, unicode punctuation → space,
collapse whitespace, accents kept, word-level Levenshtein.

## 8-clip multilingual screen

Two FLEURS clips per language (en/de/fr/es, short + long; 139.5 s total),
explicit language, `clean` mode:

| Leg | Mean WER | Peak VRAM | Aggregate RTF |
|---|---|---|---|
| Nano bf16 | **0.047** | 1604 MiB | 0.068 |
| Nano fp16 | 0.051 | 1602 MiB | — (first-clip warmup 15.75 s) |
| Full bf16 | 0.063 | 3632 MiB | 0.46 (offload-bound) |
| Full Q8_0 GGUF | 0.063 | 2658 MiB | 0.055 |
| Whisper, no anchor | 0.059 | 1156 MiB | 0.105 |
| Whisper, truncated anchor | 0.287 | 1156 MiB | — (translation bug, below) |

Two things worth recording:

- **Q8_0 GGUF produced identical WERs to full bf16 on all 8 clips** —
  the quantization is lossless at this resolution. The full model was
  also *worse* than Nano on the long German clip in both precisions
  (0.238 vs 0.095), a reminder that "full" is not uniformly better.
- The identical English-long WER (0.119) for every model is a FLEURS
  reference artifact: hypothesis `others. Writing as well` vs reference
  segmentation `others' writings as well as` — 5 of the 42 words.

The Whisper-with-anchor row is the STYLE_ANCHOR finding below, not a
Whisper quality result.

## English 50-clip expansion

50 seeded `en_us` FLEURS train clips (471 s, 1018 reference words), all
legs 50/50 with no errors:

| Leg | Mean WER | Corpus WER (errors) | Exact clips | RTF | Peak VRAM |
|---|---|---|---|---|---|
| Full Q8_0 GGUF | **0.0195** | 0.0236 (24) | 38/50 | 0.051 | 2626 MiB |
| Whisper, no anchor | 0.0211 | 0.0275 (28) | 38/50 | 0.175 | 1156 MiB |
| Whisper, production anchor | 0.0283 | 0.0314 (32) | 36/50 | 0.175 | 1158 MiB |
| Nano bf16 | 0.0302 | 0.0354 (36) | 35/50 | 0.048 | 1266 MiB |

Paired per-clip against Whisper-noanchor: GGUF 4 better / 2 worse / 44
same (a tie at the top); Nano 1 / 7 / 42 (a hair behind); production
anchor 1 / 2 / 47 — **the full English anchor is essentially harmless on
English** (net +4 word errors over 1018). GGUF-full and Nano produced
identical hypotheses on 34/50 clips. The worst remaining clips are
dominated by number-format conventions (`2-3 km`, `utc+1`, `100,000` in
the reference vs spelled-out hypotheses) and reference typos (reference
`restaining` where the hypothesis' `restraining` is correct).

The ranking vs the 8-clip screen reversed (Nano was best there), which
is the small-sample noise showing. Read together: **full-Q8 ≈ Whisper >
Nano by a hair**, on clean short read speech only. Timing bases differ
(GGUF numbers are batch compute time; the others are per-clip wall time
on short clips, which inflates Whisper's overhead), so treat the RTF gap
as "Cohere is several times faster", not an exact constant.

## Hungarian is a hard blocker

Cohere Transcribe 2.0 supports 14 languages (ar de el en es fr it ja ko
nl pl pt vi zh) — Hungarian is not one of them, and there is no graceful
degradation:

- **Explicit `language="hu"` is rejected** in every runtime: Transformers
  `TemplateError: Unsupported language: 'hu'`; GGUF CLI exits 1 with
  `run: unsupported language`.
- **Auto-detect hallucinates fluently.** On a 45 s Hungarian clip (Pom
  Pom audiobook excerpt, no ground truth): Nano produced Latin-script
  gibberish; full bf16 and Q8_0 GGUF both produced nearly identical
  Japanese katakana gibberish. None of it errors.
- **Whisper transcribed the same clip into correct, accented Hungarian.**

This matches the existing server lesson that the old Cohere ONNX model
also cannot do Hungarian
([api-sse-and-auth.md](lessons/api-sse-and-auth.md#28-language-must-be-threaded-end-to-end--routers-prompt-and-decode)):
Cohere 2.0 improves quality/speed on supported languages but does not
change the Hungarian answer. Any Cohere adoption therefore needs
mandatory language routing with a Whisper fallback, and auto-detect on
unsupported audio must never be trusted to fail loudly — it does not.

## Speed, size and VRAM

- **Speed:** Cohere legs run at RTF ≈ 0.05 on the 1650 once warm (Nano
  and GGUF-full alike); Whisper measured ≈ 0.11–0.18 RTF on these short
  clips. Audio over 35 s is auto-chunked at quiet points and works: a
  65 s English concat ran at RTF 0.067 (Nano) / 0.048 (GGUF).
- **Size:** Nano weights 0.93 GB, GGUF Q8_0 2.35 GB, full bf16 4.31 GB,
  Whisper files 1.6 GB.
- **VRAM:** Nano ≈ 1.6 GB peak, Whisper ≈ 1.16 GB, GGUF-full ≈ 2.66 GB,
  full-bf16 3.63 GB — the last leaves no room for ECAPA/VAD on a 4 GB
  card. Co-residency arithmetic also kills the "load both" idea: Nano +
  Whisper ≈ 2.76 GB before VAD/ECAPA (tight but conceivable), full +
  Whisper is impractical.

## Word timestamps

Cohere 2.0 produces word timings (Transformers alignment head;
transcribe.cpp `--timestamps word`). Existence was verified (21/21 words
timed, 0 unaligned, contiguous, on a 10 s English clip), and accuracy was
cross-checked against Whisper `word_timestamps=True` on the same clip —
21/21 words matched:

| Boundary | Median \|Δ\| | Mean \|Δ\| | Max \|Δ\| | Bias (Cohere − Whisper) |
|---|---|---|---|---|
| Starts | 0.080 s | 0.089 s | 0.250 s | +0.088 s |
| Ends | 0.080 s | 0.079 s | 0.250 s | +0.078 s |

Nano's first 8 words showed the same pattern (median 0.090 s, bias
+0.109/+0.069 s). So Cohere's boundaries sit systematically ~80–90 ms
later than Whisper's, with ~80 ms median agreement.

That is **consistency, not proven accuracy**: FLEURS ships transcripts
without timings, and Whisper's own word timestamps are cross-attention
estimates. No ground truth exists in this data to say which boundary is
truer. For speaker attribution a ~0.1–0.25 s boundary disagreement only
matters for words straddling a turn edge. Caveat for the GGUF path:
batch JSONL output carries no word timings; word mode is stdout text —
integrating timestamps from GGUF means parsing the stdout format.

## STYLE_ANCHOR side finding

The spike's most consequential result was not about Cohere. In the
8-clip ablation (fr/es/de × anchor on/off ×
`condition_on_previous_text` on/off), the English `initial_prompt` alone
caused Whisper to **translate instead of transcribe** on the long French
and Spanish clips (WER 0.934 / 0.961 with the anchor vs 0.131 / 0.039
without), despite explicit `language='fr'`/`'es'`; the outputs were
accurate English paraphrases. `condition_on_previous_text` was
irrelevant; German long also degraded (0.048 → 0.143). The production
code normalizes the language (`whisper.py:332`) but then unconditionally
sets `initial_prompt` to the English anchor
(`whisper.py:356`: `kwargs["initial_prompt"] = ctx or STYLE_ANCHOR`).

Two qualifications before anyone acts on this:

1. The translation ablation used a *truncated* anchor in the spike
   environment (faster-whisper 1.2.1); the full production anchor was
   only run on English, where it is harmless (above).
2. Earlier in-container verification found the full anchor does not hurt
   Hungarian. The non-English risk with the *full* anchor is therefore
   plausible but not directly measured.

The safe direction is a language-aware anchor: English anchor only when
the resolved language is `en`, no anchor for `auto` (the prompt is
applied before detection) or other explicit languages until tested, with
caller `context` still taking precedence. Verify in-container with the
production anchor and versions before changing decode behaviour. See
lesson 28 in [api-sse-and-auth.md](lessons/api-sse-and-auth.md#28-language-must-be-threaded-end-to-end--routers-prompt-and-decode).

## Integration implications

If Cohere 2.0 is ever integrated, none of these are optional:

- **Container upgrade for the Transformers path:** Cohere 2.0 needs
  Python ≥ 3.11 and transformers ≥ 5.27; the production container is
  Python 3.10 / transformers 4.57.6. That is a base-image rebuild, not a
  pip bump.
- **GGUF path means a sidecar:** build/package transcribe.cpp for sm75,
  supervise the subprocess, parse its stdout/JSONL, account for its
  VRAM outside the ORT arena system. The spike build worked (conda nvcc
  user-space toolchain) but is not production packaging.
- **Language routing is mandatory** (above), including the GUI/client
  language lists and a Whisper fallback for Hungarian and `auto`.
- **VRAM:** only Nano coexists plausibly with Whisper + VAD/ECAPA on
  4 GB; full models effectively preclude the current phase-unload
  sharing with diarization embeddings.

## Caveats

- Clean, short, read speech (FLEURS) plus one Hungarian audiobook clip
  without ground truth. Noisy far-field, overlapping speech, and the
  server's real meeting recordings were not tested; the model card's
  far-field claims (full 8.13% / nano 12.95%) did not reproduce as a
  differentiator here because that condition was absent.
- n = 8 multilingual, n = 50 English. The two screens disagree on
  Nano-vs-Whisper ranking; neither supports a strong quality claim.
- Spike environment versions (transformers 5.27.1, torch 2.15 cu132,
  faster-whisper 1.2.1) differ from the production container
  (transformers 4.57.6, torch 2.5.1+cu121). Speeds are GTX 1650 numbers.
- The 0.119 English-long WER shared by all models is a reference
  artifact, and several worst-clip errors in the 50-clip screen are
  number-format or reference-typo artifacts — corpus WERs flatter no
  model here, they just bound the differences as small.
