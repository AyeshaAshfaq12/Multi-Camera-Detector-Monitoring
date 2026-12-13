# Multi Camera Detector Monitoring

Label-free estimation of per-camera person-detector precision and recall from cross-camera ground-plane
agreement on WILDTRACK. `Plan.md` (local only, git-ignored) holds the full design; the README holds the public pre-registration and amendments; `configs/default.yaml`
mirrors them. Never tune pre-registered values after seeing results.

- Python package: `src/mcdm/`, CLI `python -m mcdm {download,geometry,detect,evaluate,figures,all}`.
- Venv: `.venv/` (Windows: `.venv/Scripts/python`). Tests: `python -m pytest -q`.
- CPU only. Detections are cached in `cache/` (Parquet); delete a cache file to recompute it.
- `data/`, `models/`, `cache/` are git-ignored; `results/` (tables and figures) is committed.

## Project skills

Skills are installed project-locally in `.claude/skills/` (git-ignored, not committed). Sources:

| Source                                   | Skills                                                                    |
|------------------------------------------|---------------------------------------------------------------------------|
| https://github.com/garrytan/gstack       | `gstack/` + linked skills (`/review`, `/qa`, `/office-hours`, `/ship`, …) |
| https://github.com/petergyang/no-ai-slop | `no-ai-slop`                                                              |
| https://github.com/emilkowalski/skills   | `animate`, `emil-design-eng`, `review-animations`, …                      |
| https://github.com/pbakaus/impeccable    | `impeccable`                                                              |

To reinstall on a fresh clone: copy each repo's skill folders into `.claude/skills/`, then for gstack run
`git clone --depth 1 https://github.com/garrytan/gstack.git .claude/skills/gstack && (cd .claude/skills/gstack && ./setup --local --yes)` from the repo root.

## gstack
Use /browse from gstack for all web browsing. Never use mcp__claude-in-chrome__* tools.
