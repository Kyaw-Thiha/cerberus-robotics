# Agent M report — Isaac Sim knowledge tooling (CPU only)

To: Kevin. Scope: harness check, Isaac Sim 6.2.0 agent skills, NVIDIA knowledge MCP
server, trust test, write-up. Claims are tagged MEASURED / READ / INFERRED.

## 1. Harness result: SUPPORTED

**SUPPORTED for both Streamable HTTP and stdio transports** (MEASURED + READ).

- omp is installed at `/home/kevin/.bun/bin/omp`, version `19.4.8` (MEASURED:
  `omp --version`).
- Its installed package ships the MCP schema and transports:
  - `src/config/mcp-schema.json` defines `stdio` (`command`/`args`/`env`/`cwd`, line 160),
    `http` ("Streamable HTTP transport", lines 208-209) and legacy `sse`.
  - `src/mcp/transports/index.ts` exports `http`, `sse`, `stdio`.
  - Transports are implemented, not just typed: `src/mcp/transports/http.ts:2` is
    "MCP HTTP transport (Streamable HTTP)"; `stdio.ts` and `sse.ts` exist.
- Discovery (READ): user file `~/.omp/agent/mcp.json` (`getMCPConfigPath("user")`,
  `pi-utils/src/dirs.ts:1223-1228`); project file `<repo>/.omp/mcp.json`
  (`dirs.ts:643`); fallback `<repo>/mcp.json` or `.mcp.json`
  (`src/discovery/mcp-json.ts`).
- CLI (MEASURED, `omp --help`): `--only-mcp=<names>` restricts loading to named servers;
  `--no-tools` loads no MCP. In-session management (READ,
  `src/modes/controllers/mcp-command-controller.ts:371-373`):
  `/mcp add <name> [--scope project|user] [--url <url> --transport http|sse] [--token <token>] [-- <command...>]`,
  plus `/mcp list`, `/mcp test`, `/mcp reload`.

Exact registration shape (placeholders only):

```json
{
  "mcpServers": {
    "isaacsim-knowledge": {
      "type": "http",
      "url": "http://localhost:9904/mcp"
    }
  }
}
```

placed in `~/.omp/agent/mcp.json` (user) or `<repo>/.omp/mcp.json` (project), or:

```
/mcp add isaacsim-knowledge --scope user --url http://localhost:9904/mcp --transport http
```

`${VAR}` / `${VAR:-default}` expansion works in config strings (READ:
`src/discovery/helpers.ts:558-572`). We did not modify either config.

## 2. Skills: 5 vendored, Apache-2.0

Location: `docs/ref/isaacsim_skills/`, one folder per skill, `SKILL.md` copied verbatim
plus the files each skill links to (scripts, `examples.md`). Provenance and per-file
SHA-256s are in `docs/ref/isaacsim_skills/README.md`.

Source: `https://github.com/isaac-sim/IsaacSim`, tag `v6.2.0`, commit
`74a9356b20250dd60337d90b4b4d913c9454d32b`, retrieved 2026-12-07 (MEASURED: tag list and
tree via `git ls-remote` / GitHub API; files fetched from `raw.githubusercontent.com`).

| Skill | Covers |
|---|---|
| `urdf-mjcf-to-usd-conversion` | URDF/MJCF import, collision options (`collision_type` = Convex Hull / Convex Decomposition / Bounding Sphere / Bounding Cube, `collision_from_visuals`), joint and drive config on import |
| `physics-simulation` | rigid bodies, colliders, contact materials, drive modes (`force`/`acceleration`), solver position/velocity iteration counts, CCD, PhysX vs Newton |
| `usd-articulation` | articulation roots, multi-arm joint hierarchies, validation |
| `isaac-sim-sensor` | RTX cameras, LiDAR, IMU, contact sensors |
| `isaac-camera` | camera prims, render products, intrinsics, lens distortion |

License: **Apache-2.0** (READ: repo `LICENSE` at the tag; every `SKILL.md` frontmatter
says `license: Apache-2.0`). Redistribution inside the repo is permitted; the license text
is kept at `docs/ref/isaacsim_skills/LICENSE-IsaacSim.txt`. Files were not edited.

Gap: none of the five skills documents `contactOffset`/`restOffset` (grep), so that one
sub-topic (test question 1) still needs the online physics docs.

## 3. NVIDIA knowledge MCP server: NOT UP

Reason: **`NVIDIA_API_KEY` is absent** (MEASURED by name only:
`env | cut -d= -f1 | grep -iE 'nvidia|ngc'` matched nothing; `${NVIDIA_API_KEY:+set}`
empty). Per the rules we did not create an account or key. Steps 3 and 4 stopped there;
the trust test was **not run**.

What is READ from the upstream README
(`NVIDIA-Omniverse/kit-usd-agents`, `source/mcp/isaacsim_mcp/README.md`, main @
`4ce780d65907`, package `isaacsim-mcp` 2.2.3, Apache-2.0):

- Endpoint `http://localhost:9904/mcp` (Streamable HTTP, POST `/mcp`); no `GET /health`.
- Five knowledge/search tools; it does not control a simulator.
- `NVIDIA_API_KEY` authenticates NVIDIA-hosted embeddings, reranking and LLM calls.
  Cloud option needs no GPU; the local NIM option needs 1-2 GPUs + `NGC_API_KEY` and was
  not considered.
- Docker build ~10-15 min / ~1.35 GB, needs Poetry, Python 3.11-3.13, Git LFS.

Environment (MEASURED): Docker 29.9.2 daemon reachable, git-lfs present, but Python is
3.14.8 (outside the package's `<3.14`) and Poetry is absent, so a local build here would
also need a 3.12/3.13 interpreter and Poetry.

To bind loopback only, run:
`docker run --rm -p 127.0.0.1:9904:9904 --env-file ../.env isaacsim-mcp:latest`
(upstream publishes `-p 9904:9904`, i.e. all interfaces).

## 4. Five-question trust test: NOT RUN

No server, no answers. Table and grading plan: `docs/ref/isaacsim_mcp_test.md`. The
server should not be relied on until it is filled and no more than 2 of 5 are
WRONG/WRONG-VERSION.

## 5. Three kinds of "Isaac Sim MCP" (claims checked)

- (a) NVIDIA knowledge server — this task; prepared, not running (above).
- (b) Community control servers — **deferred**: they require a live, interactive Kit on a
  GPU box (billed), which this task forbids.
  - `whats2000/isaacsim-mcp-server`: README says "Built for Isaac Sim 5.1.0 - 6.0.1";
    connects over TCP to `localhost:8766`; 43 tools incl. "execute Python". So the
    brief's 5.1.0-6.0.1 claim is **correct** and it does not cover our 6.2.0 pin (READ).
  - `serionist/omniverse-mcp`: README says "Tested on Isaac Sim 6.2 (Windows and Linux)
    and 5.1 (Linux)"; `execute_script`/`run_script_job` "Run Python inside Kit"; stdio
    server with a token-protected bridge (READ). Confirmed.
  - The brief's "Kit segfaults on some launches" is **not found** in either README;
    `serionist` documents a possible permanent hang in Kit 110 / Isaac Sim 6.2's renderer
    instead. Treat "segfault" as unverified (INFERRED), not upstream fact.
- (c) Bundled skills — done (section 2).

## 6. What Kevin needs to decide/provide

1. **`NVIDIA_API_KEY`** — generate at <https://build.nvidia.com/settings/api-keys>
   (sign in -> Generate API Key). Scope: only the knowledge server's cloud calls
   (embeddings, rerank, LLM). Cost: NVIDIA documents free prototyping access for
   Developer Program members with rate limits; production requires paid AI Enterprise
   (from $4,500/GPU/year for self-hosting). No per-token price is in the server README
   (READ: <https://docs.api.nvidia.com/nim/docs/product>). Keep it an env var; never in
   git.
2. If the build runs on this laptop: Python 3.12/3.13 and Poetry (MEASURED absent/Python
   3.14.8), or build elsewhere and only run the image here.
3. Then: start the container bound to `127.0.0.1`, register with omp as in section 1, run
   `/mcp test isaacsim-knowledge`, and fill the 5-question table before trusting it.

## 7. Hygiene

- No key was printed, stored, or committed; no `.env`, `~/.ssh`, or `~/.omp/agent/mcp.json`
  contents were read (the last only `stat`ed: exists, 551 bytes).
- Secret-pattern scan over `docs/ref/` found nothing.
- No spend, no GPU, no account, no open port, no merge, no other worktree touched.
- Nothing was added to global/project omp config; activation is documented, opt-in.
- No KEYLIKE value was observed.

## 8. Commits

- `ed4d74ce486e8637c22de16f18dd919e8d407769` — skills, tooling doc, decisions, test stub.
- `47c59bb8d70162bd293148a050afce732a705153` — this report (a follow-up metadata commit
  records these hashes).

Push result is in the session reply; a failure is expected in this environment and the
exact command is given there.
