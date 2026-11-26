#pragma once

struct Hypergraph;

// Sequential emulation of the published Jet refiner for bisection.
// Candidates are boundary vertices whose gain is at least
// -floor(c * internal weight), with c = 0.25 on the finest level and
// 0.75 on every coarser level. An afterburner keeps moves whose
// conditional gain stays positive. Those moves are applied together,
// ignoring balance, and a rebalancer then moves the highest-gain
// vertices off the overloaded side. The best balanced partition is
// restored. Stops after 12 rounds without an improvement.
// Returns the number of rounds executed.
int jet_ref_refine(Hypergraph& h, double eps, bool finest);

// Localized FM, emulated the way a shared-memory run interleaves searches.
// Many short FM searches start at boundary vertices. They take turns moving
// one vertex on a single shared partition. The concatenated move sequence is
// then replayed and replaced by its best balanced prefix.
// Returns the number of passes executed.
int lfm_refine(Hypergraph& h, double eps);
