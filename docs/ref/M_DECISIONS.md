# Agent M — open choices log

- 2026-12-07 — Skills source: GitHub `isaac-sim/IsaacSim` at tag `v6.2.0` (commit `74a9356`) via the tree API + raw files, not the pip wheel — exact version pin, and avoids downloading a multi-GB wheel or cloning the repo.
- 2026-12-07 — Copied only 5 of the 40+ skills (`urdf-mjcf-to-usd-conversion`, `physics-simulation`, `usd-articulation`, `isaac-sim-sensor`, `isaac-camera`), with their referenced scripts/examples — matches the requested topics; smaller and still self-consistent.
- 2026-12-07 — Vendored the files verbatim under Apache-2.0 (repo LICENSE copy included) rather than a links-only manifest — the license permits redistribution and offline files are more useful to agents.
- 2026-12-07 — Did not modify `~/.omp/agent/mcp.json` or add a project `.omp/mcp.json` / `mcp.json`; documented the exact opt-in instead — zero effect on other agents' startup, trivially reversible.
- 2026-12-07 — Did not read `~/.omp/agent/mcp.json` (551 bytes, exists) because MCP configs can hold keys; checked only existence via `stat` — binding hygiene rule.
- 2026-12-07 — Chose MCP server name `isaacsim-knowledge` in all examples instead of upstream's `isaac-sim-mcp` — avoids a possible collision with a hosted registration.
- 2026-12-07 — Stopped Step 3 at the key check: `NVIDIA_API_KEY` absent, and did not build the Docker image — without a key the server cannot answer a single tool call, and rebuilding adds ~1.35 GB and Poetry/Python-3.13 work for no testable gain; no account or key created.
- 2026-12-07 — Steps 3/4 documentation uses `-p 127.0.0.1:9904:9904` rather than upstream's `-p 9904:9904` — loopback-only publishing satisfies the no-open-ports rule.
- 2026-12-07 — Did not install or run either community control server — they need a live Kit on a GPU box, which this CPU-only/no-spend task forbids; documented as deferred.
- 2026-12-07 — No KEYLIKE value was seen in any output.
