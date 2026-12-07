# Isaac Sim knowledge MCP — 5-question trust test

**Status: NOT RUN.**

Reason: the server was not started because `NVIDIA_API_KEY` is absent from this
environment (checked by variable name only). The task rules forbid creating an account or
key, so Step 3 stopped before build/run and Step 4 could not execute.

When the server is up at `http://localhost:9904/mcp`, ask exactly these five questions
through an omp session with the server registered, record the verbatim answers, and check
each against the Isaac Sim 6.2 documentation. Verdicts: VERSION-CORRECT, WRONG-VERSION,
WRONG, UNVERIFIABLE. Stop and warn if more than 2 of 5 are WRONG or WRONG-VERSION.

| # | Question | Answer | Verdict |
|---|---|---|---|
| 1 | How do contact offset and rest offset interact with thin fingers closing on a small cube, and when is CCD needed? | not asked | NOT RUN |
| 2 | What collision options does the URDF importer have in Isaac Sim 6.2 (convex hull, convex decomposition, collision from visuals), and where is the collision data written? | not asked | NOT RUN |
| 3 | How are articulation solver position and velocity iteration counts set in Isaac Sim 6.2, and what are the defaults? | not asked | NOT RUN |
| 4 | How are mimic joints and coupled finger joints represented in USD and imported from URDF? | not asked | NOT RUN |
| 5 | Which drive modes exist for articulation joints (force vs acceleration, stiffness and damping), and which one does a position-controlled gripper need? | not asked | NOT RUN |

Verdict: **server not evaluated; do not rely on it until this table is filled.**

Reference material for grading is already in-repo:
`docs/ref/isaacsim_skills/physics-simulation/SKILL.md` (contacts, solver, drives),
`docs/ref/isaacsim_skills/urdf-mjcf-to-usd-conversion/SKILL.md` (importer collision
options), and `docs/ref/isaacsim_skills/usd-articulation/SKILL.md` (joint hierarchy and
drives). Cross-check against
<https://docs.isaacsim.omniverse.nvidia.com/latest/> at the 6.2 version selector.
