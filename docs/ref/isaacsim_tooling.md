# Isaac Sim knowledge tooling for coding agents

Status: **skills vendored, NVIDIA knowledge MCP server NOT running** (no `NVIDIA_API_KEY`
in this environment). Nothing here spends money; the server, when started, binds to
`localhost` only.

All claims below are tagged MEASURED (we ran it), READ (from upstream docs/source, with a
citation), or INFERRED.

## 1. Does our harness (omp) speak MCP?

**SUPPORTED — both Streamable HTTP and stdio** (MEASURED + READ).

Machine: omp `19.4.8` at `/home/kevin/.bun/bin/omp` (MEASURED: `omp --version`).

Evidence from the installed package
(`/home/kevin/.bun/install/global/node_modules/@oh-my-pi/pi-coding-agent`):

- `src/config/mcp-schema.json` defines three server shapes:
  - stdio: `command`, `args`, `env`, `cwd` (lines ~146-186; enum `"stdio"` at line 160);
  - Streamable HTTP: `type: "http"`, `url`, `headers` (enum `"http"` at line 208,
    description "Streamable HTTP transport." at line 209);
  - legacy SSE: `type: "sse"`, `url`, kept for compatibility.
- `src/mcp/transports/index.ts` exports `./http`, `./sse`, `./stdio`; the HTTP transport
  file opens with "MCP HTTP transport (Streamable HTTP)" (`src/mcp/transports/http.ts:2`).
- Config discovery: user scope `~/.omp/agent/mcp.json` (`getMCPConfigPath("user")`,
  `pi-utils/src/dirs.ts:1223-1228`); project scope `<repo>/.omp/mcp.json`
  (`getProjectAgentDir` = `<cwd>/.omp`, `dirs.ts:643`); plus standalone
  `<repo>/mcp.json` and `<repo>/.mcp.json` as a fallback provider
  (`src/discovery/mcp-json.ts`, priority 5).
- `${VAR}` and `${VAR:-default}` are expanded in every config string
  (`src/discovery/helpers.ts:558-572`), so secrets can stay as env-var references.
- CLI: `omp --only-mcp=<names>` loads only named servers; `omp --no-tools` loads no MCP
  (MEASURED: `omp --help`).
- In-session slash command (READ: `src/modes/controllers/mcp-command-controller.ts:371-373`):

```
/mcp add <name> [--scope project|user] [--url <url> --transport http|sse] [--token <token>] [-- <command...>]
/mcp list | /mcp test <name> | /mcp reload
```

### Exact registration shapes (placeholders only)

User-level file `~/.omp/agent/mcp.json` (do not commit this file):

```json
{
  "mcpServers": {
    "isaacsim-knowledge": {
      "type": "http",
      "url": "http://localhost:9904/mcp",
      "enabled": true
    }
  }
}
```

Project-level `.omp/mcp.json` uses the same shape. A stdio server uses:

```json
{
  "mcpServers": {
    "example-stdio": {
      "command": "/path/to/executable",
      "args": ["--flag"],
      "env": { "SOME_VAR": "${SOME_VAR}" }
    }
  }
}
```

Equivalent one-liner inside an omp session:

```
/mcp add isaacsim-knowledge --scope user --url http://localhost:9904/mcp --transport http
```

We deliberately did **not** modify `~/.omp/agent/mcp.json` or add a project
`.omp/mcp.json`; see `M_DECISIONS.md`.

## 2. Skills vendored (done)

Five Isaac Sim 6.2.0 skills are copied verbatim into
`docs/ref/isaacsim_skills/`, one folder per skill, with an Apache-2.0 license copy and
SHA-256s:

| Folder | Topic |
|---|---|
| `urdf-mjcf-to-usd-conversion/` | URDF/MJCF import, importer options, collision and joints on import |
| `physics-simulation/` | rigid bodies, colliders, contact materials, joint drives and drive modes, solver iteration counts, PhysX vs Newton |
| `usd-articulation/` | articulation roots, joint hierarchies, multi-arm assembly, validation |
| `isaac-sim-sensor/` | RTX cameras, LiDAR, IMU, contact sensors |
| `isaac-camera/` | USD cameras, render products, intrinsics, lens distortion |

Source: `https://github.com/isaac-sim/IsaacSim` tag `v6.2.0`, commit
`74a9356b20250dd60337d90b4b4d913c9454d32b`, retrieved 2026-12-07. License: Apache-2.0
(repo `LICENSE`; each `SKILL.md` frontmatter says `license: Apache-2.0`), so
redistribution inside this repo is permitted with attribution. Full provenance:
`docs/ref/isaacsim_skills/README.md`.

omp can auto-discover them by adding to config (user or project):

```yaml
skills:
  customDirectories:
    - /home/kevin/Documents/Projects/cerberus-m/docs/ref/isaacsim_skills
```

omp's scanner expects one subdirectory per skill containing `SKILL.md` with a
`description` (READ: `src/discovery/helpers.ts:469-534`), which this layout satisfies.
Without that setting, agents read the files directly.
None of the five skills documents `contactOffset`/`restOffset` (checked by grep); that
topic still needs the physics docs, and it is question 1 in
`docs/ref/isaacsim_mcp_test.md`.

Official catalog (READ):
<https://docs.isaacsim.omniverse.nvidia.com/latest/development_tools/agent_skills.html>
— NVIDIA states the skills ship in the `skills/` directory and are bundled into both the
pip packages and the binary package.

## 3. NVIDIA Isaac Sim knowledge MCP server (NOT running)

Upstream: `NVIDIA-Omniverse/kit-usd-agents`, `source/mcp/isaacsim_mcp/README.md`
(main @ `4ce780d65907`, 2026-10-13; package `isaacsim-mcp` version `2.2.3`). README:
<https://github.com/NVIDIA-Omniverse/kit-usd-agents/blob/main/source/mcp/isaacsim_mcp/README.md>

Facts from that README (READ):

- Endpoint: **`http://localhost:9904/mcp`**, Streamable HTTP, POST `/mcp`. There is no
  `GET /health`; the liveness probe is an MCP `initialize` POST or
  `python check_mcp_health.py`.
- Five tools: `get_isaac_sim_instructions`, `search_isaac_sim_extensions`,
  `get_isaac_sim_extension_details`, `search_isaac_sim_code_examples`,
  `search_isaac_sim_settings`. It is a **knowledge/search server** — it does not control
  a simulator.
- Auth: `NVIDIA_API_KEY` for NVIDIA-hosted embeddings, reranking, and LLM inference.
  Deployment Option A (cloud endpoints) needs **no GPU**; Option B (local NIM) needs
  1-2 NVIDIA GPUs and `NGC_API_KEY` — we will not use Option B.
- Build/run (Docker route):
  `cd source/mcp && cp .env.example .env` (fill key), then
  `cd isaacsim_mcp && ./build-docker.sh`, then
  `docker run --rm -p 9904:9904 --env-file ../.env isaacsim-mcp:latest`.
  Cold build ~10-15 min, ~1.35 GB image; requires Poetry, Python 3.11-3.13, and Git LFS.
- In this environment: Docker 29.9.2 daemon reachable, git-lfs present, **Python 3.14.8**
  (outside the package's `>=3.11,<3.14`), Poetry absent (MEASURED). Those are additional
  blockers beyond the key.

### Why it is not up

`NVIDIA_API_KEY` is **absent** (MEASURED: name-only check; `env | cut -d= -f1 | grep -iE
'nvidia|ngc'` matched nothing; `${NVIDIA_API_KEY:+set}` empty). Per the task rules we did
not create an account or key. Consequently Step 4 (the 5-question test) was not run.

### What Kevin must provide

- A key named `NVIDIA_API_KEY`, generated at
  <https://build.nvidia.com/settings/api-keys> (sign in, "Generate API Key").
- Scope/use: authenticates the server's calls to NVIDIA cloud endpoints for embeddings,
  reranking, and LLM inference. No other permission is needed.
- Cost: NVIDIA documents free access to NIM API endpoints for prototyping via the free
  Developer Program, with rate limits; production use requires NVIDIA AI Enterprise
  (listed from $4,500/GPU/year for self-hosting). No per-token price is stated in the
  server README (READ: <https://docs.api.nvidia.com/nim/docs/product>).
- `NGC_API_KEY` is **not** needed unless someone chooses the 2-GPU local option, which we
  do not.

Once the key exists in the environment (never in git), the run is:

```bash
git clone https://github.com/NVIDIA-Omniverse/kit-usd-agents.git   # outside this repo
cd kit-usd-agents/source/mcp && cp .env.example .env                # set NVIDIA_API_KEY
cd isaacsim_mcp && ./build-docker.sh
docker run --rm -p 127.0.0.1:9904:9904 --env-file ../.env isaacsim-mcp:latest
```

Note the `127.0.0.1:` prefix: it binds the published port to loopback only, not all
interfaces (the upstream README's `-p 9904:9904` publishes on 0.0.0.0). Then register with
omp as in section 1 and run `/mcp test isaacsim-knowledge`.

## 4. Three different things called "Isaac Sim MCP"

Do not conflate them:

**(a) NVIDIA's knowledge server — this task.** `NVIDIA-Omniverse/kit-usd-agents`,
`source/mcp/isaacsim_mcp`. Read-only search over Isaac Sim extensions, code examples,
settings and docs. Talks MCP over Streamable HTTP on port 9904. No Kit, no simulation.
Needs `NVIDIA_API_KEY`. This is the one we prepared and could not start.

**(b) Community control servers — deferred.** They attach to a **running Kit/Isaac Sim**
and drive the live app, including executing arbitrary Python inside it.

- `whats2000/isaacsim-mcp-server`: stdio MCP server, connects over TCP to the
  `isaac.sim.mcp_extension` in a running Isaac Sim (`localhost:8766`). README states
  "Built for **Isaac Sim 5.1.0 - 6.0.1**" and lists 43 tools including "execute Python"
  (READ: <https://github.com/whats2000/isaacsim-mcp-server>). So it does **not**
  officially support our 6.2.0 pin — the brief's 5.1.0-6.0.1 claim is correct.
- `serionist/omniverse-mcp`: stdio MCP server plus an `ovmcp.bridge` Kit extension; README
  states "Tested on Isaac Sim 6.2 (Windows and Linux) and 5.1 (Linux)" and its
  `execute_script`/`run_script_job` tools "Run Python inside Kit" (READ:
  <https://github.com/serionist/omniverse-mcp>). Supports 6.2, needs a live Kit.
- Both need a live Kit and run arbitrary Python inside it, so they must never listen
  beyond localhost or an SSH tunnel. `serionist` refuses requests without a per-run bridge
  token and refuses web-page requests (READ: its README, "The bridge token").

Deferred because: they require an interactive Kit/Isaac Sim on a GPU box (billed GPU time,
which this task forbids), and Kit itself is not reliable on every launch. The brief's
"Kit segfaults on some launches" is **not** corroborated by either README — `serionist`
does document that "Kit 110 (Isaac Sim 6.2) can hang for good inside NVIDIA's renderer"
(READ), which is a hang, not a segfault. Treat the segfault wording as unverified
(INFERRED/prior experience), not as an upstream fact.

**(c) Bundled skills — done.** Markdown workflow guides (`SKILL.md`) shipped in the Isaac
Sim repo/package under `skills/`; no server, no network, no key. Five are vendored in
`docs/ref/isaacsim_skills/`.

## 5. Cost summary

| Item | Cost |
|---|---|
| Vendored skills | none (Apache-2.0 files in-repo) |
| omp MCP client | none beyond normal model usage |
| Knowledge server build | local CPU/Docker only; ~1.35 GB image, 10-15 min |
| Knowledge server runtime | NVIDIA-hosted embeddings/rerank/LLM via `NVIDIA_API_KEY`; free prototyping tier with rate limits per NVIDIA; production requires paid AI Enterprise |
| Community control servers | deferred; would need a billed GPU box running Kit |

## 6. Security rules applied

- The key is an environment variable only (`NVIDIA_API_KEY`), passed to Docker via
  `--env-file`. It is not in this repo, not in the omp MCP config, not in R2, not in logs
  or reports. We never printed a value; helpers print variable **names** only.
- The server binds to `127.0.0.1` only. No port is opened to the internet.
- `~/.omp/agent/mcp.json` was not read (it can contain keys); its existence was checked
  with `stat` only, and its contents were never printed.
- Community control servers (b) are documented but not installed; if ever used, localhost
  or an SSH tunnel only, because they execute arbitrary Python in Kit.

## 7. What is NOT set up

- NVIDIA knowledge MCP server: not built, not running, not registered — blocked on the
  missing `NVIDIA_API_KEY` (and, for a build here, Poetry and Python <=3.13).
- The 5-question trust test: not run (see `docs/ref/isaacsim_mcp_test.md`).
- Community control servers: deliberately deferred.
- No global or project omp MCP/skill config was modified; activation is documented above
  as an explicit opt-in.
