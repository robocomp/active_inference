# FM1: LTOM false memories

Changes
- countable_concept: remember_own_death stores the belief at death (rc::death_log_prior, common/recall_match/own_deaths.h), not the time-average. Merged-away (retire_instance(drop, true)) and never-measured (matched_looks == 0) nodes store nothing.
- ltom_agent: Entry::exist_prob = latest owner statement (was the mean); Repertory::absorb + entry_merge.h collapse_duplicates: two dead entries of one class and room are one memory when rc::one_or_two (the live engine's comparison, kappa 0 = beliefs only) says P(one) > 1/2. Called from compute() when a life ends. Entries with links/moves or alive are never touched. Later statements of the same uid revise the worth (it is the latest).
Tests: countable death_record_test (new), merge_identity_test, ltom test_entry_merge (new), test_repertory (RO3 pooled test changed to latest-statement), repertory_io/links/human: all pass. specificworker_lifecycle.cpp and ltom specificworker.cpp pass -fsyntax-only (no full agent link).
Not done / flagged
- LTOM cannot tell a never-measured live node: needs a new attribute (cortex reinstall). Agent-side own-death record covers it; LTOM entry for such a node stays until it collapses or another owner statement.
- ltom's merge model (round 2): class footprint prior mean+spread from the class manifest; room area = the room outline area read from the graph (Sighting.room_area_m2). A class with no manifest prior (table, cabinet, bottle) or a room never seen with an outline is NOT compared. Collapse runs when a life ends, so an area learned later is used at the next death.
- RO3's time-average protected real chairs ending on a dip; duplicates from that are now collapsed instead. Needs a live tour to confirm.
- Not run: the whole countable ctest suite (only affected targets built: merge_identity_test, death_record_test). No golden/replay re-recorded or run.
