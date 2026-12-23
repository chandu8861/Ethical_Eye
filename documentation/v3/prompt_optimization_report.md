# Prompt Optimization Report (v3.0)

## Single-shot full-page prompt vs 3-stage chained prompt router

| Metric | Single-Shot | Chained (3-Stage) | Delta |
|---|---|---|---|
| Est. tokens/page | 550 | 185 | -365 (66.4% reduction) |
| API calls/page | 1 | up to 3 (stages 2-3 conditional) | conditional |
| Cache hit (stage 3) | no | yes (SQLite explanation_cache) | yes |

## Notes
- Token counts are estimates (chars/4). Stage 2 (vision) and Stage 3 (explanation) run only when Stage 1 signals need_vision.
- Clean pages and certain rule matches are skipped at Gate 0 (0 tokens).
- Chained router routes through the local OpenCV visual engine by default; Qwen VLM is optional.