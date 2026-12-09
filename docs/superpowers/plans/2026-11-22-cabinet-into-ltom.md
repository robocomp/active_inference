# Cabinets into long-term object memory — plan (for the objects session)

Status: handed to the objects session 2026-11-22 (owner: "put the cabinet issue as a plan for objects session"). NOT
started. Until it lands, warm-start tours do NOT run cabinet_concept (owner: "for now do not start the agent").

**Goal:** the kitchen's cabinets (threerooms-piso.wbt: Worktop1–4, worktop_3, around (−8.2…−6.2, 5.4…6.7) world) are stored
by ltom_agent in a store tour and come back under their stored uid in a warm start (`LTOM_SEED`), like every other class.

## What is wrong (measured, kitchenstore1 2026-11-22)

1. **No uid on kitchen births.** cabinet_concept has two birth paths. The tracker path (`cabinet_scene_graph.cpp:101`) sets
   `object_uid` from `common/instance_identity`; the **kitchen-of-runs path** the live config uses
   (`specificworker_lifecycle.cpp` ~640–680, `[kitchen] BIRTH`) creates `object` nodes with `object_subtype="cabinet"` but
   **never sets `object_uid`**. ltom_agent skips any object without one (`ltom_agent/src/graph_sightings.cpp`,
   "pre-step-1 binary"), so no cabinet ever reached the repertory: 25 kitchen births in kitchenstore1, 0 stored, and no
   `instance_identity.csv` was ever written.
2. **Identity is the (wall, tier) cell, named after a wall** (`cabinet_w14_base`, `cabinet_w21_base`, `cabinet_peninsula`).
   Wall segment ids are not stable across runs/rooms, so the name cannot carry identity into memory.
3. **Churn.** The same cell is born again and again: `cabinet_peninsula` ×9, `cabinet_w21_base` ×5, `cabinet_w13_up` ×3,
   `cabinet_w14_base` ×3 in one 20-min tour. Storing that would store churn (each re-birth a new life, or with uids a new
   object).
4. **A cabinet is born OUTSIDE the room** (owner, seen live 2026-11-22) — impossible by the lifecycle contract
   (CONCEPT_AGENT_LIFECYCLE.md: birth is inside the current room). The tracker path of the other agents logs
   `birth at (x,y) room … — inside`; the kitchen path's `[kitchen] BIRTH … run=(x,y)` states no room membership at all, so
   the kitchen path apparently never asks. Suspect first: the peninsula/island cell (`wall_seg_id < 0`,
   `cabinet_peninsula`, run=(−3.16,1.34) in kitchenstore1), which has no wall to hang from.
5. **No recall on the kitchen path.** Recall (`rc::recall::decide`, `recall_room`) is wired into the tracker birth; a kitchen
   cell birth never consults the `ltom_recall_*` candidates.

## Tasks (the objects session writes the detailed TDD steps; each ends testable)

0. **No cabinet outside the room.** Find which cell is born outside (log the cell's footprint against
   `rc::room::current_room`'s polygon at every kitchen birth, as the tracker path does) and make room membership part of
   the kitchen birth the way it is for every other agent — as evidence in the model (a footprint outside the room has no
   support), not as a new gate, per CLAUDE.md. Test: replay/unit — a cell whose footprint lies outside the polygon is never
   born; the live tour logs every kitchen birth as inside.
1. **Stop the churn first.** Find why a live cell is re-born (retirement then re-birth? a cleanup/re-create cycle?).
   Test: replay or a live kitchen look — each (wall, tier) cell born once per visit. This is a precondition: a uid on a
   churning node only multiplies memories.
2. **A uid per kitchen cell.** Issue `object_uid` from `InstanceCounter` at a cell's first birth (agent id 21), persisted in
   `etc/instance_identity.csv`; the node name stays as the objects session prefers, but the uid — not the wall-keyed name —
   is the identity ltom stores. Test: unit — a born cell carries `object_uid`, the counter file advances, a re-observed
   cell keeps its uid.
3. **Recall on the kitchen birth.** Before issuing a new uid, offer the cell's birth to the shared recall
   (`rc::recall::decide` over the `ltom_recall_*` cabinet candidates in the latched room), exactly as the tracker path does;
   a recalled cell takes the stored uid. Matching is by pose + extent in the room frame, not by wall id. Test: unit with a
   synthetic candidate at the cell's pose → stored uid reused; one 1.5 m away → new uid.
4. **Live acceptance.** Store tour with cabinet_concept, then `make_objects_fixture.sh` immediately, then a warm start
   (`LTOM_SEED=<fixture>`): every stored cabinet recalled with its uid, no duplicate cabinet uid born while one is live
   (`ltom_recall_report.py` row `cabinet`). Then cabinet_concept goes back into the warm-start agent list.

## Constraints

House rules (CLAUDE.md): no thresholds (matching is the recall posterior), and/or/not, type-attributed attributes, SIGTERM
only, -j8. Webots CLAIM/FREE with the room and chat sessions. Commit and merge on the owner's word.

## Context for the objects session

- Warm-start tooling (chat session, uncommitted on main): `ltom_recall_test.sh` `LTOM_SEED=<fixture>`;
  `make_objects_fixture.sh` (strips unconfirmed links + permanence; run it right after the store tour). Fixtures:
  `crossing/fixtures/three_rooms_objects2` (calib1, 11 objects, no fridge) and `three_rooms_objects3` (kitchenstore1, 9
  objects incl. the fridge).
- cabinet_concept built in the ltom-permanence worktree 2026-11-22 (it had no binary there).
