#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>

#include "serial/hypergraph.hpp"

// Vertices with no net of two or more pins, and the hypergraph of the rest.
struct ActiveSplit {
  Hypergraph active;
  std::vector<int> old_of;     // active id -> id in the parent graph
  std::vector<int> active_of;  // parent id -> active id, or -1
  std::vector<int> isolates;
};

ActiveSplit split_isolates(const Hypergraph& h);

// Heaviest isolate first, into the currently lighter part. Connectivity does
// not depend on these vertices: they touch no net that has two pins.
void binpack_isolates(std::vector<int>& part, const std::vector<int>& weight,
                      const std::vector<int>& isolates);

// Merge every small-net component whose cluster weight fits under c_max.
// Nets with fewer than 2 pins or more than tau pins are ignored. Cluster
// count does not fall below stop_at. Returns the number of clusters merged
// away. rep/cw/matched are the ref_cluster_level state (rep[v] is the
// canonical cluster, cw is valid on canonical ids).
int merge_components_into(const Hypergraph& h, std::vector<int>& rep,
                          std::vector<int>& cw, std::vector<char>& matched,
                          int& nclusters, int c_max, int tau, int stop_at);

// Iterative hub-net removal. Each round deletes the `hubs` largest nets that
// touch the giant component, then merges the small components that fall off
// when their weight fits under c_max.
int slash_merge_into(const Hypergraph& h, std::vector<int>& rep,
                     std::vector<int>& cw, std::vector<char>& matched,
                     int& nclusters, int c_max, int hubs, int stop_at);

// Vertex ids in the order small components are emitted. Domain assignment
// cuts this order into contiguous chunks.
std::vector<int> slashburn_order(const Hypergraph& h, int hubs);

// Sequential Louvain on the bipartite vertex-net graph, edge weight w(e)/|e|.
// Nets with more than max_net pins are left out. Local moving and
// aggregation repeat until the modularity gain falls below 1e-4. Returns a
// dense community id per vertex. A vertex with no net in the graph gets the
// community of the first large net it touches, so the leaves of one hub
// share an id; a vertex with no net at all is a community of its own.
std::vector<int> louvain_communities(const Hypergraph& h, uint64_t seed,
                                     int max_net = 1000,
                                     double* modularity = nullptr);

// Communities onto parts, heaviest first into the lightest part. Weight is
// the pin count of a community's vertices. Returns the part of every vertex.
std::vector<int> binpack_communities(const Hypergraph& h,
                                     const std::vector<int>& community,
                                     int parts);

// order: 0 natural, 1 random, 2 slashburn, 3 prepart (min incident net),
// 4 community (louvain_communities; parts is ignored).
std::vector<int> assign_domains(const Hypergraph& h, int parts, int order,
                                uint64_t seed);

// Domain restriction for the coarsener. A null bind disables it. Reject is
// false whenever the two vertices share a domain, or the level is past
// local_levels. Cross-domain pairs are counted either way.
void experiment_bind_domain(const int* domain, int n, int level,
                            int local_levels);
void experiment_unbind_domain();
bool experiment_domain_on();
bool experiment_reject_merge(int v, int u);
// Filter mode: the rating skips cross-domain candidates instead of dropping
// the vertex when its best one is cross-domain. Off unless set.
void experiment_set_domain_filter(bool on);
bool experiment_domain_filter();
bool experiment_same_domain(int v, int u);
void experiment_merge_counts(int64_t& cross_rejected, int64_t& cross_accepted);

// Pins whose net touches more than one domain.
void domain_cross_pins(const Hypergraph& h, const std::vector<int>& domain,
                       int64_t& pins, int64_t& cross);

// 0/1/2+ transition accounting. Disabled calls return immediately.
struct TransStats {
  int64_t pin_updates = 0;
  int64_t transitions = 0;
  int64_t updates_bucket[4] = {};
  int64_t transitions_bucket[4] = {};
};
void trans_enable(bool on);
void trans_reset();
void trans_observe(int src_count, int dst_count, int net_size);
TransStats trans_snapshot();
void trans_report(FILE* out);
