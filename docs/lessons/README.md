# Lessons learned (rule index)

These are hard-won bugs that **will** reappear if violated. The rule is stated
here; the evidence, measurements and mechanism live in the linked detail file.
Follow these when modifying any code — and read the detail file before changing
anything the rule covers.

### Diarization, speaker identity, uncertainty policy
| # | Rule | Detail |
|---|---|---|
| 1 | Speaker labels are ALWAYS `Speaker N`, 1-indexed — never `SPEAKER_00` | [diarization](docs/lessons/diarization-and-speakers.md) |
| 3 | Segments are speech-length, not window-length; windows are for embeddings only | [diarization](docs/lessons/diarization-and-speakers.md) |
| 4 | Merge nearby VAD regions (<0.5s gap) before splitting | [diarization](docs/lessons/diarization-and-speakers.md) |
| 11 | Reordering the pipeline requires updating ALL downstream code | [diarization](docs/lessons/diarization-and-speakers.md) |
| 29 | Auto-collect gates on the speaker's CUMULATIVE total, not a per-chunk cap | [diarization](docs/lessons/diarization-and-speakers.md) |
| 30 | Uncertain speaker: suppress the IDENTITY, keep the text; one policy module, `uncertainty.enabled: false` is the rollback | [diarization](docs/lessons/diarization-and-speakers.md) · [user docs](docs/uncertain-speakers.md) |
| 32 | `num_speakers` selects a DIFFERENT clustering path (hard k, no greedy merge) | [diarization](docs/lessons/diarization-and-speakers.md) |
| 33 | Verify diarization on a SHORT clip too — 52-min files hide over-clustering | [diarization](docs/lessons/diarization-and-speakers.md) |
| 39 | A learned-but-unnamed speaker is a PENDING profile: excluded from every match until the user names it (or merges it into someone they already have), the client must say so out loud, and the UI must let the user LISTEN to it — an unnamed profile whose audio cannot be played is a row of counts, not an identification | [diarization](docs/lessons/diarization-and-speakers.md) |
| 40 | ONE boundary engine (`speaker/boundary.py::cut_between`) decides every cut; a cluster is not a person, so naming is withheld when the largest cluster owns the speech | [diarization](docs/lessons/diarization-and-speakers.md) |
| 41 | Learn a voiceprint from the boundaries the TRANSCRIPT uses (trimmed to whole VAD sections) — a mid-word snippet becomes a reference for cutting the next run's boundaries | [diarization](docs/lessons/diarization-and-speakers.md) |
| 43 | Naming reads a DISTANCE and learning reads a CONFIDENCE; a match in the 0.325–0.35 band gets the speaker's name and is refused for learning, on purpose. Learn from `docs/lessons/diarization-and-speakers.md` before touching either threshold. | [diarization](docs/lessons/diarization-and-speakers.md) · [user docs](docs/uncertain-speakers.md) |
| 45 | Flagging an outlier snippet is an ACCUSATION: conservative by construction (MAD cut AND the 0.35 naming floor), never a deletion — flag, let the user keep or remove, and never let a bulk delete re-embed per snippet. One embedding pass feeds both refine and consolidation. | [diarization](docs/lessons/diarization-and-speakers.md) |
| 46 | A cohesion split whose groups come out too close is RE-JOINED into one part, not refused — refusing discarded the largest clusters on every file, and a split closer than a single voice's own spread is evidence of one voice. Do NOT gate any group, re-joined or not, on its maximum pairwise distance: it grows with the span count, and a real speaker the user had already learned scored higher on it than the synthetic blend the gate was built to reject. | [diarization](docs/lessons/diarization-and-speakers.md) |

### Identity, registration and admin
| # | Rule | Detail |
|---|---|---|
| 47 | Identity is a STRING resolved per request and threaded down: session → DB token → static key (`user_<sha256(key)[:16]>`, **never** `default`) → 401. Every DB accessor defaults to `DEFAULT_USER`, so a call site that forgets `user_id=` silently reads another identity's rows instead of failing. `_websocket_user` and `get_current_user` share ONE resolver (`resolve_api_key_user`) so one key has one scope on both transports. | [auth](docs/lessons/identity-registration-admin.md) |
| 48 | Email sign-up is **throttle-then-flag** (10/600 s per client, rightmost `X-Forwarded-For` hop; then the flag, **404** so a disabled route is indistinguishable from an unmounted one), creates an UNVERIFIED row, and **never signs anybody in**. A mail failure DELETES the row (503). An unverified or disabled account is a **403 with a reason**; a wrong password is a 401. | [auth](docs/lessons/identity-registration-admin.md) |
| 49 | A Google sign-up's `user_id` IS the normalised email address, resolved by **subject, never by address**. `email_taken` deliberately does NOT consult `google_identities`, so a username signup for an address a Google vault uses is allowed and safe. `/api/auth/google/start` is gated on **configuration, not the registration flag** — turning registration off must not sign out existing users. The `oauth_state` lives in the server-side session and is blanked **before** it is compared (consumed either way). | [auth](docs/lessons/identity-registration-admin.md) |
| 50 | Authorization is a DEPLOYMENT CONSTANT, not a role column: `TRANSCRIBE_ADMIN_USER` (default empty ⇒ **nobody**) is a plain equality. An admin delete **keeps** data and reports counts unless `?purge=true` is passed explicitly — one boolean argument must not be able to destroy another user's recordings. `/shutdown` is gated on `require_admin` because stopping the process cancels other users' jobs. | [auth](docs/lessons/identity-registration-admin.md) |
| 51 | An absolute URL must carry the URL prefix EXACTLY once, however the base was spelled. `TRANSCRIBE_EXTERNAL_URL` is set either way in practice (`https://host` or `https://host/asr-mcp`), so `_public_base` appends the prefix only when the base does not already end with it **on a path-segment boundary**. Unconditional appending built `/asr-mcp/asr-mcp/...`, and the symptom was a 404 on the confirmation link — indistinguishable, to the user, from a token being refused. The confirmation link and the Google redirect URI must be built by the SAME helper. | [auth](docs/lessons/identity-registration-admin.md) |

### GPU sharing
| # | Rule | Detail |
|---|---|---|
| 44 | `is_gpu_oom` must recognise every wording a runtime uses, INCLUDING a load-time failure — cuBLAS fails at `cublasCreate()` with `CUBLAS_STATUS_ALLOC_FAILED`, which mentions no allocation of ours, and an unbuilt session kills every embedding endpoint | [gpu](docs/lessons/gpu-and-onnx-runtime.md) |

### ASR decoding internals (Cohere ONNX)
| # | Rule | Detail |
|---|---|---|
| 7 | Mel must be split into overlapping ≤30s windows for the encoder | [decoding](docs/lessons/asr-decoding.md) |
| 8 | KV cache names map `present.` → `past_key_values.` after step 0 | [decoding](docs/lessons/asr-decoding.md) |
| 12 | Prompt tokens come from `token_to_id` lookups in a fixed exact order | [decoding](docs/lessons/asr-decoding.md) |
| 13 | Mel features must match the reference pipeline exactly (nperseg/noverlap/mode/z-norm) | [decoding](docs/lessons/asr-decoding.md) |
| 14 | `attention_mask` covers full past + current length; `position_ids` offset by `past_seq_len` | [decoding](docs/lessons/asr-decoding.md) |
| 15 | Cohere timestamps are `<\|spltokenN\|>` tokens, not `<\|1.23\|>` | [decoding](docs/lessons/asr-decoding.md) |
| 16 | Decode long audio in ≤30s windows; never swallow a partial window error | [decoding](docs/lessons/asr-decoding.md) |

### GPU / ONNX Runtime
| # | Rule | Detail |
|---|---|---|
| 5 | ORT has no `ORTRuntimeError`; catch `Exception` and gate on `is_gpu_oom(e)` | [gpu](docs/lessons/gpu-and-onnx-runtime.md) |
| 6 | Embedding GPU OOM → CPU fallback with fbank chunking | [gpu](docs/lessons/gpu-and-onnx-runtime.md) |
| 27 | Arena discipline: cap at creation → shrink per run → clear the old session before reloading | [gpu](docs/lessons/gpu-and-onnx-runtime.md) |

### API, SSE and auth
| # | Rule | Detail |
|---|---|---|
| 9 | Long-running upload endpoints return `text/event-stream` | [api](docs/lessons/api-sse-and-auth.md) |
| 10 | Authenticated `fetch()` needs `credentials: 'same-origin'` | [api](docs/lessons/api-sse-and-auth.md) |
| 19 | SSE producers must yield (`sleep(0.01)`) AND run heavy work off-loop | [api](docs/lessons/api-sse-and-auth.md) |
| 20 | Last middleware added is outermost; do not reorder Session/Auth | [api](docs/lessons/api-sse-and-auth.md) |
| 25 | `stage: "done"` finishes the job — progress events must not use it | [api](docs/lessons/api-sse-and-auth.md) |
| 28 | `language` must be threaded router → prompt → decode, not forced to English | [api](docs/lessons/api-sse-and-auth.md) |
| 38 | A proxy refuses the body before the app sees it — a 413 may be HTML, and a 409 means "wait", not "failed" | [api](docs/lessons/api-sse-and-auth.md) |

### Streaming, frontend and output
| # | Rule | Detail |
|---|---|---|
| 17 | Every second of the timeline is covered by exactly one turn | [turns](docs/lessons/transcription-turns.md) |
| 18 | Exact turn boundaries come from uncollapsed VAD + voiceprint attribution | [turns](docs/lessons/transcription-turns.md) |
| 21 | CSS for JS-generated elements must not be scoped under classes JS never adds — and a pane must *compose* the shared classes, not declare a private copy | [frontend](docs/lessons/frontend-and-client.md) |
| 22 | Display the REFINED segments, not raw diarization | [frontend](docs/lessons/frontend-and-client.md) |
| 23 | Progress UI needs per-window time interpolation | [frontend](docs/lessons/frontend-and-client.md) |
| 24 | Paragraph breaks at pauses snap to a sentence end within 40 chars | [frontend](docs/lessons/frontend-and-client.md) |
| 26 | Never pin `state.*_session`; resolve it live at call time | [frontend](docs/lessons/frontend-and-client.md) |
| 31 | Streaming: one speech state per turn, validate `len(data) >= 8`, bounded queue, coalesce short turns, gate non-speech, flush on disconnect | [streaming](docs/lessons/streaming-websocket.md) |
| 34 | Live: the mic channel IS the identity evidence — never voiceprint-match it; WS auth precedes `accept()` | [live design](docs/lessons/live-client-design.md) |
| 35 | `Turn.audio` is float32 on the server, int16 bytes on the client — normalise with `samples_as_float32`; live match gates are calibrated, not guessed | [live design](docs/lessons/live-client-design.md) |
| 36 | A second live channel requires LVT1 turn frames — the legacy raw-PCM path drops channel 1; browsers have no WASAPI loopback, so channel 1 is `getDisplayMedia` tab/system audio | [live design](docs/lessons/live-client-design.md) |
| 37 | Level the input ONCE in the capture chain (both clients, shared constants); `desired = TARGET/rms` — dividing by the already-gained level settles at a geometric mean that looks like convergence | [live design](docs/lessons/live-client-design.md) |
| 42 | A live boundary is the client's CLAIM and the server's DECISION: Silero trims the edges, a timeline guard refuses a `start_sample` that goes backwards, and a merged turn carries its gap as silence so the declared span equals the audio sent | [live design](docs/lessons/live-client-design.md) |

### Reference documents

**Topic documentation** — what a subsystem does, written for a reader:

| Document | Covers |
|---|---|
| [docs/api.md](docs/api.md) | Every route, its authentication, and the conventions that hold across all of them |
| [docs/architecture.md](docs/architecture.md) | Components, auth flow, GPU backend, model lifecycle, Whisper backend, audio formats |
| [docs/build.md](docs/build.md) | Docker image base, layer/cache order, ONNX Runtime GPU packaging rule |
| [docs/processing.md](docs/processing.md) | The request shape, the 13-step pipeline, turn preparation, the boundary engine, the three ASR backends, live streaming, progress events |
| [docs/voiceprints.md](docs/voiceprints.md) | Profile creation, pending profiles, one-file-one-contribution, the integrity audit and rebuild, outlier consolidation, naming-vs-learning |
| [docs/ui.md](docs/ui.md) | The five tabs, the design system, and the traps (`jsStr` in `onclick`, template-literal markup, redraws that close folds) |
| [docs/uncertain-speakers.md](docs/uncertain-speakers.md) | User-facing description of the uncertainty policy: JSON shape, every `attribution_reason`, both naming gates, and the known limitation on short recordings |
| [INSTALLATION.md](INSTALLATION.md) | Install, reverse proxy, every server setting and what it does, and how to configure each authentication method |
| [README.md](README.md) | Overview and pointers; nothing is documented there that is not documented better elsewhere |

**Evidence and history** — why each rule above exists:

- [docs/lessons/](docs/lessons/) — one file per subsystem with the full evidence behind
  each rule above.
- [docs/lessons/live-client-design.md](docs/lessons/live-client-design.md) — why the
  live client's final text comes from the live ASR cache rather than a re-transcription,
  the two rejected alternatives, and the trigger for revisiting the decision.
- [docs/lessons/identity-registration-admin.md](docs/lessons/identity-registration-admin.md)
  — the auth/registration port: what the per-user separation actually fixed,
  the credential store, email sign-up, Google sign-in and the admin, with the
  port-parity decisions and the call-site traps each phase surfaced.
- [docs/boundary-measurements.md](docs/boundary-measurements.md) — the **measured**
  A/B behind lesson 40, the two results that do not flatter it, the corrections
  to the original plan, and the honest list of what is still uncalibrated.
- [docs/cohere2-whisper-evaluation.md](docs/cohere2-whisper-evaluation.md) — the
  Cohere Transcribe 2.0 vs Whisper spike: tied English quality, faster Cohere,
  the Hungarian hard blocker, GGUF/Transformers integration costs, and the
  `STYLE_ANCHOR` translation finding.
