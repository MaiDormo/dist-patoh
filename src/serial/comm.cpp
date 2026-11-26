#include "serial/comm.hpp"
#include <algorithm>

void CommLog::print() const {
  printf("%-12s %12s\n", "phase", "bytes");
  printf("%-12s %12lld\n", "distribute", (long long)ph_distribute);
  printf("%-12s %12lld\n", "shuffle", (long long)ph_shuffle);
  printf("%-12s %12lld\n", "contract", (long long)ph_contract);
  printf("%-12s %12lld\n", "init", (long long)ph_init);
  printf("%-12s %12lld\n", "frontier", (long long)ph_frontier);
  printf("%-12s %12lld\n", "reconcile", (long long)ph_reconcile);
  printf("%-12s %12lld\n", "mirrors", (long long)ph_mirrors);
  printf("%-12s %12lld\n", "TOTAL-bulk", (long long)bulk_bytes);
  printf("%-12s %12lld\n", "ctrl", (long long)ctrl_bytes);
  printf("tiers: nvlink=%lldB fabric=%lldB | merges: gpu=%lld node=%lld cross=%lld\n",
         (long long)nvlink_bytes, (long long)fabric_bytes,
         (long long)merges_intra_gpu, (long long)merges_intra_node, (long long)merges_inter_node);
  printf("slack: raw_updates=%lld slack_filtered=%lld (saved %.1f%%)\n",
         (long long)raw_mirror_updates, (long long)slack_filtered_updates,
         raw_mirror_updates > 0 ? 100.0 * (1.0 - (double)slack_filtered_updates / (double)raw_mirror_updates) : 0.0);
  if (hub_impulse_pins > 0) {
    printf("hub_events: events=%lld pins=%lld (compressed %.1fx)\n",
           (long long)hub_impulse_events, (long long)hub_impulse_pins,
           (double)hub_impulse_pins / (double)std::max<int64_t>(1, hub_impulse_events));
  }
  printf("rounds=%lld batches=%lld items=%lld per_move_msgs=%lld "
         "col_reduce=%lld col_calls=%lld mask_shipped=%lld\n",
         (long long)frontier_rounds, (long long)bulk_batches,
         (long long)items_sent, (long long)per_move_msgs,
         (long long)column_reduces, (long long)column_reduce_calls,
         (long long)mask_shipped_bytes);
}
