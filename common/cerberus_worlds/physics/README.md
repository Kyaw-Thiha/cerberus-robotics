# `common/cerberus_worlds/physics` — object physics for USD scenes

**Verdict first (session 17, CPU measurement with controls): the GRScenes `interaction` variant is PRESENT.** Every
pickable in `start_result_interaction.usd` already carries a rigid body, a collision API and a PhysX
convex-decomposition + mesh-merge collider on its `Instance` child. The `raw` variant has none; `navigation` has
backdrop colliders but no bodies. Evidence and resolution reports: `docs/physics_binder.md`.

Consequences for this package:

* **The generic binder is OPTIONAL.** It exists for scene sources that ship no physics (raw/navigation variants, other
  datasets) and for the one gap the dataset leaves: **no `MassAPI`**. `mass_overlay.py` fills that gap with assigned
  masses. If an asset already has bodies and colliders, use the mass overlay, not the binder.
* **Nothing here is a measurement of behaviour.** Masses are ASSIGNED (density by category × collider volume, clamped);
  collider behaviour and any grasping are GPU questions. `drop_test.py` is written and has **not** run on a GPU.

## What is here

| module | role |
|---|---|
| `physics_audit.py` | Step 1 measurement with positive/negative/referenced-model/removed-model controls and a per-stage unresolved-reference report |
| `mass_overlay.py` | writes `physics_mass_overlay.usda` (MassAPI per pickable) and reports lightest/median/heaviest per category; payload clamp derived from the embodiment's gripper effort + config friction/safety |
| `support.py` | geometric horizontal top surfaces from upward-facing collider meshes; candidates, pickables on each, reach test, recipe writer |
| `readiness.py` | table over scenes whose interaction variant and models are already on R2, with a fetch budget |
| `drop_test.py` | GPU experiment: settle as placed, then drop each sampled object 0.2 m; CPU `--self-test` only |
| `core/` | targets, shapes, mass, overlay writer/composition, CPU validation |
| `adapters/` | GRScenes (`interactive_obj_list.json`) and a generic name/glob adapter |
| `vendor/grscenes_preprocess.py` | the dataset authors' own script, MIT, unmodified; needs Isaac Sim, not run |
| `batch.py` | one overlay per scene + the older per-scene physics table |

Composition rule that cost a debugging pass: the overlay must be **stronger than the scene's root layer**, not merely
its strongest sublayer. The scene root authors explicit `apiSchemas` lists that erase weaker prepends, so
`core/overlay.open_with_overlay()` builds an anonymous root with `subLayers = [overlay, scene]`. Loaders must do the
same (the drop test writes exactly that wrapper).

## Run

```bash
python3 -m common.cerberus_worlds.physics.physics_audit controls --dir /tmp/controls
python3 -m common.cerberus_worlds.physics.mass_overlay --scene <interaction.usd> \
    --interactive <interactive_obj_list.json> --out-overlay mass.usda --out-json mass.json
python3 -m common.cerberus_worlds.physics.support --scene <interaction.usd> \
    --interactive <interactive_obj_list.json> --mass-json mass.json \
    --out-json surfaces.json --out-recipe manip.yaml
python3 -m common.cerberus_worlds.physics.drop_test --self-test --scene ... --overlay ... --interactive ...
```

Tests: `python3 -m pytest common/cerberus_worlds/physics/tests -q` (USD tests skip without `usd-core`).
