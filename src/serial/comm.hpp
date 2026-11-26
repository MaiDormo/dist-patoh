#pragma once
#include <cstdint>
#include <cstdio>

// Bulk-superstep communication accounting (CPU emulation of T0/T1/T2/CTRL).
// Design rule under test (tab:comm): communicate per batch/level, never per FM
// move.  The counters are written by real code paths:
//   * send_bulk()        - every legal transfer (one per superstep)
//   * send_move()        - a per-move transfer; a design violation, so tests
//                          fail if any code path ever takes it
//   * log_mask()         - shipping a full mask instead of a changed-id list
//   * note_column_reduce()- the Px>1 column collective; px == 1 is local
// A test that asserts these are zero is only meaningful because the increment
// paths exist (see check_dist_patoh --selftest-wire).
struct CommLog {
  int px = 1;  // processor-column width; 1 => no column collective
  int64_t bulk_bytes = 0;   // emulated T1 bulk transfers (thread merge / memcpy)
  int64_t ctrl_bytes = 0;   // host bootstrap / gather
  int64_t per_move_msgs = 0;
  int64_t column_reduces = 0;
  int64_t mask_shipped_bytes = 0;
  int64_t frontier_rounds = 0;
  int64_t bulk_batches = 0;       // one per bulk superstep
  int64_t items_sent = 0;         // records, not bytes
  int64_t column_reduce_calls = 0;  // includes the Px==1 local fast path
  bool distributed = false;       // distribute runs once per run
  int64_t ph_distribute = 0, ph_shuffle = 0, ph_contract = 0, ph_init = 0;
  int64_t ph_frontier = 0, ph_reconcile = 0, ph_mirrors = 0;

  // Hierarchical hardware tier accounting:
  int64_t nvlink_bytes = 0;
  int64_t fabric_bytes = 0;
  int64_t merges_intra_gpu = 0;
  int64_t merges_intra_node = 0;
  int64_t merges_inter_node = 0;

  // Refinement slack filtering accounting:
  int64_t raw_mirror_updates = 0;
  int64_t slack_filtered_updates = 0;

  // Sharded hub impulse event compression:
  int64_t hub_impulse_events = 0;
  int64_t hub_impulse_pins = 0;

  void send_bulk(int64_t bytes, int64_t items = 0) {
    bulk_bytes += bytes;
    bulk_batches++;
    items_sent += items;
  }
  // Deliberate violation path: never called by the pipeline.
  void send_move(int64_t bytes = 0) {
    per_move_msgs++;
    bulk_bytes += bytes;
  }
  // Deliberate violation path: full masks must never cross the interconnect.
  void log_mask(int64_t bytes) {
    mask_shipped_bytes += bytes;
    bulk_bytes += bytes;
  }
  // Column combine: one bulk ReduceScatter when px > 1, local otherwise.
  void note_column_reduce(int64_t items = 0) {
    column_reduce_calls++;
    if (px > 1) {
      column_reduces++;
      send_bulk(items * 4, items);
    }
  }

  void log_distribute(int64_t b) {
    ph_distribute += b;
    send_bulk(b);
  }
  // Distribution happens once per run, even when the V-cycle is entered
  // recursively (the coarse seed reuses the same DIST).
  void log_distribute_once(int64_t b) {
    if (distributed) return;
    distributed = true;
    log_distribute(b);
  }
  void log_shuffle(int64_t b, int64_t items = 0) { ph_shuffle += b; send_bulk(b, items); }
  void log_contract(int64_t b, int64_t items = 0) { ph_contract += b; send_bulk(b, items); }
  void log_init(int64_t b, int64_t items = 0) { ph_init += b; send_bulk(b, items); }
  void log_frontier(int64_t b, int64_t items = 0) {
    ph_frontier += b;
    send_bulk(b, items);
    frontier_rounds++;
  }
  void log_reconcile(int64_t b, int64_t items = 0) { ph_reconcile += b; send_bulk(b, items); }
  void log_mirrors(int64_t b, int64_t items = 0) { ph_mirrors += b; send_bulk(b, items); }
  void log_ctrl(int64_t b) { ctrl_bytes += b; }

  // The doc's invariants: bulk supersteps only, no masks, and column
  // collectives only when a column actually has more than one member.
  bool bulk_only() const {
    return per_move_msgs == 0 && mask_shipped_bytes == 0 &&
           column_reduces == 0;
  }
  void print() const;
};

// Emulation of the Px>1 column collective (min for sketches, + for gains).
// At Px == 1 the column has one member and the combine is local; the call is
// still recorded so the accounting can prove which branch ran.
struct ColumnModel {
  CommLog* log = nullptr;
  void reduce_level(int64_t items) {
    if (log) log->note_column_reduce(items);
  }
};
