// One seeded run of the v3 pipeline. Prints a single CSV row and, with --csv,
// appends that row. Stage times are MlStats fields, not DIST_PATOH_TIME text.
//
//   eval_pipeline --mtx file.mtx [--k 2] [--seed 0]
//                 [--mode classic|owned|resident|nested|ref|phg]
//                 [--refiner jet|fm|fm+flow|jetref|lfm]
//                 [--coarsen-frac 0.05] [--coarsen-to 500] [--gpus 4]
//                 [--eps 0.05] [--csv results.csv]
//
// --seed 0 leaves sketch.seed and the initial-partition RNG at their
// historical values, so classic mode reproduces the v3 cuts. A positive
// seed offsets both.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "../src/dist_patoh/experiments.hpp"

#include "csr.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/comm.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/init_partition.hpp"
#include "../src/dist_patoh/multilevel.hpp"
#include "../src/dist_patoh/score.hpp"

namespace {

std::string stem(const std::string& path) {
  auto slash = path.find_last_of('/');
  std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
  auto dot = s.rfind('.');
  if (dot != std::string::npos) s = s.substr(0, dot);
  return s;
}

MlParams v3_params(int owned_gpus) {
  MlParams mp;
  mlparams_profile_v3(mp);
  // Match bench_dist_patoh --profile v3, which produced the baseline v3 column.
  mp.coarsen_to = 500;
  mp.coarsen_frac = 0.05;
  mp.nseeds = 32;
  mp.phi = 0.25;
  mp.gain_floor = 0.0;
  mp.jet_mode = 2;
  mp.nodes = 2;
  mp.nemu_gpus = 8;
  mp.nvlink_boost = 0.20;
  mp.owned_gpus = owned_gpus;
  return mp;
}

const char* kHeader =
    "matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,"
    "ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,"
    "owned_gpus,owned_mismatches,"
    "ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,"
    "nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes";

}  // namespace

void set_env_flag(const char* key, const char* value) {
  if (value && value[0]) setenv(key, value, 1);
  else unsetenv(key);
}

int main(int argc, char** argv) {
  std::string mtx, csv, mode = "classic", refiner = "jet";
  std::string level_csv, kway = "direct", domain_order = "natural", bf = "off";
  std::string rb_log;
  int k = 2, seed = 0, gpus = 4;
  double coarsen_frac = 0.05, eps = -1.0;
  int coarsen_to = 500;
  int peel = 0, cc_tau = 0, slash = 0, sync = 0, domains = 0, local_levels = 0;
  int fm_sched = 0, fm_limit = 0, refine_diag = 0, count_trans = 0;
  int fm_ranks = 0, diff = 0, star = 0, groups = 0;
  bool set_frac = false, set_to = false, set_eps = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--k" && i + 1 < argc) k = std::atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--coarsen-frac" && i + 1 < argc) {
      coarsen_frac = std::atof(argv[++i]);
      set_frac = true;
    } else if (a == "--coarsen-to" && i + 1 < argc) {
      coarsen_to = std::atoi(argv[++i]);
      set_to = true;
    } else if (a == "--refiner" && i + 1 < argc) refiner = argv[++i];
    else if (a == "--gpus" && i + 1 < argc) gpus = std::atoi(argv[++i]);
    else if (a == "--eps" && i + 1 < argc) {
      eps = std::atof(argv[++i]);
      set_eps = true;
    } else if (a == "--csv" && i + 1 < argc) csv = argv[++i];
    else if (a == "--level-csv" && i + 1 < argc) level_csv = argv[++i];
    else if (a == "--kway" && i + 1 < argc) kway = argv[++i];
    else if (a == "--peel" && i + 1 < argc) peel = std::atoi(argv[++i]);
    else if (a == "--cc-tau" && i + 1 < argc) cc_tau = std::atoi(argv[++i]);
    else if (a == "--slash" && i + 1 < argc) slash = std::atoi(argv[++i]);
    else if (a == "--sync" && i + 1 < argc) sync = std::atoi(argv[++i]);
    else if (a == "--bf" && i + 1 < argc) bf = argv[++i];
    else if (a == "--domains" && i + 1 < argc) domains = std::atoi(argv[++i]);
    else if (a == "--domain-order" && i + 1 < argc) domain_order = argv[++i];
    else if (a == "--local-levels" && i + 1 < argc) local_levels = std::atoi(argv[++i]);
    else if (a == "--fm-sched" && i + 1 < argc) {
      std::string s = argv[++i];
      fm_sched = (s == "fine") ? 1 : (s == "coarse") ? 2 : 0;
    } else if (a == "--fm-limit" && i + 1 < argc) fm_limit = std::atoi(argv[++i]);
    else if (a == "--refine-diag" && i + 1 < argc) refine_diag = std::atoi(argv[++i]);
    else if (a == "--count-trans" && i + 1 < argc) count_trans = std::atoi(argv[++i]);
    else if (a == "--rb-log" && i + 1 < argc) rb_log = argv[++i];
    else if (a == "--fm-ranks" && i + 1 < argc) fm_ranks = std::atoi(argv[++i]);
    else if (a == "--diff" && i + 1 < argc) diff = std::atoi(argv[++i]);
    else if (a == "--star" && i + 1 < argc) star = std::atoi(argv[++i]);
    else if (a == "--groups" && i + 1 < argc) groups = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (mtx.empty() || k < 2 || seed < 0 ||
      (mode != "classic" && mode != "owned" && mode != "resident" &&
       mode != "nested" && mode != "ref" && mode != "phg") ||
      (refiner != "jet" && refiner != "fm" && refiner != "fm+flow" &&
       refiner != "jetref" && refiner != "lfm") ||
      (kway != "direct" && kway != "rb" && kway != "rb+kfm") ||
      (bf != "off" && bf != "oracle" && bf != "rating") ||
      (domain_order != "natural" && domain_order != "random" &&
       domain_order != "slashburn" && domain_order != "prepart" &&
       domain_order != "community") ||
      (fm_ranks > 1 && refiner != "fm" && refiner != "fm+flow") || diff < 0 ||
      star < 0 || star > 3 || groups < 0) {
    std::fprintf(stderr,
                 "usage: eval_pipeline --mtx file.mtx [--k 2] [--seed 0] "
                 "[--mode classic|owned|resident|nested|ref|phg] [--refiner jet|fm|fm+flow|jetref|lfm] "
                 "[--kway direct|rb|rb+kfm] [--peel 0|1] [--cc-tau N] [--slash H] "
                 "[--sync 0|1] [--bf off|oracle|rating] "
                 "[--domains M] [--domain-order natural|random|slashburn|prepart|community] "
                 "[--local-levels L] [--fm-sched off|fine|coarse] [--fm-limit N] "
                 "[--fm-ranks P (with --refiner fm or fm+flow)] [--diff R] "
                 "[--star 0|1|2|3] [--groups P] "
                 "[--level-csv path] [--count-trans 0|1] [--refine-diag 0|1]\n");
    return 2;
  }
  if (!set_eps) eps = k <= 2 ? 0.05 : 0.10;
  if (mode == "owned" && gpus < 1) gpus = 1;

  std::fprintf(stderr, "[pipeline] load %s k=%d seed=%d mode=%s\n", mtx.c_str(), k,
               seed, mode.c_str());
  CSR csr = load_matrix_market(mtx);
  Hypergraph h = build_hypergraph(csr);
  MlParams mp = v3_params(mode == "owned" ? gpus : 0);
  if (mode == "resident") {
    mp.owned_gpus = 0;
    mp.resident_gpus = gpus < 1 ? 1 : gpus;
  }
  if (mode == "nested") mp.init_nested = 1;
  if (mode == "ref") mp.coarsen_mode = 3;
  if (mode == "phg") {
    mp.coarsen_mode = 4;
    mp.coarsen_frac = 0;
  }
  if (refiner == "fm" || refiner == "fm+flow") mp.refine_fm = 1;
  else if (refiner == "jetref") mp.refine_jetref = 1;
  else if (refiner == "lfm") mp.refine_lfm = 1;
  if (refiner == "fm+flow") mp.refine_flow = 1;
  if (set_frac) mp.coarsen_frac = coarsen_frac;
  if (set_to) mp.coarsen_to = coarsen_to;
  mp.peel_isolates = peel ? 1 : 0;
  mp.kway_style = (kway == "rb") ? 1 : (kway == "rb+kfm") ? 2 : 0;
  mp.fm_sched = fm_sched;
  mp.fm_limit = fm_limit;
  mp.domains = domains;
  mp.local_levels = local_levels;
  mp.domain_order = domain_order == "random" ? 1
                    : domain_order == "slashburn" ? 2
                    : domain_order == "prepart" ? 3
                    : domain_order == "community" ? 4
                                                 : 0;
  // Community restriction holds on every level.
  if (domain_order == "community") mp.local_levels = 1 << 30;
  mp.fm_ranks = fm_ranks;
  mp.refine_diag = refine_diag;
  mp.log_levels = level_csv.empty() ? 0 : 1;
  set_env_flag("DIST_PATOH_REF_SYNC", sync ? "1" : nullptr);
  set_env_flag("DIST_PATOH_REF_CC", cc_tau > 1 ? std::to_string(cc_tau).c_str() : nullptr);
  set_env_flag("DIST_PATOH_REF_SLASH", slash > 0 ? std::to_string(slash).c_str() : nullptr);
  set_env_flag("DIST_PATOH_BF_ORACLE", bf == "oracle" ? "1" : nullptr);
  set_env_flag("DIST_PATOH_BF_RATING", bf == "rating" ? "1" : nullptr);
  set_env_flag("DIST_PATOH_RB_LOG", rb_log.empty() ? nullptr : rb_log.c_str());
  set_env_flag("DIST_PATOH_REF_DIFF", diff > 0 ? std::to_string(diff).c_str() : nullptr);
  std::string star_flag = star > 0 ? std::to_string(star) : std::string();
  set_env_flag("DIST_PATOH_REF_STAR", star > 0 ? star_flag.c_str() : nullptr);
  mp.refine_groups = groups;
  std::string rb_tag = stem(mtx) + "|k" + std::to_string(k) + "|s" + std::to_string(seed);
  set_env_flag("DIST_PATOH_RB_TAG", rb_log.empty() ? nullptr : rb_tag.c_str());
  trans_reset();
  trans_enable(count_trans != 0);
  if (seed > 0) {
    mp.sketch.seed += (uint64_t)seed;
    mp.partition_seed = (uint64_t)seed;
  }

  CommLog comm;
  MlStats stats;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> labels;
  if (k == 2) {
    BisectResult b = multilevel_bisect_dist(h, eps, mp, &comm, &stats);
    labels = std::move(b.part);
  } else {
    labels = recursive_bisect_dist(h, k, eps, mp, &comm, RecurObjective::Connectivity,
                                   &stats);
  }
  double ms_total =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
          .count();
  KWayScore sc = score_kway(csr, labels, k);
  int64_t refine_bytes = mp.resident_gpus > 0
                             ? stats.resident_round_bytes
                             : mp.owned_gpus > 0
                                   ? stats.owned_cross_bytes
                                   : (comm.ph_frontier + comm.ph_reconcile + comm.ph_mirrors);

  std::string tag = refiner == "jet" ? mode : mode + "+" + refiner;
  if (kway != "direct") tag += "+" + kway;
  if (peel) tag += "+peel";
  if (cc_tau > 1) tag += "+cc" + std::to_string(cc_tau);
  if (slash > 0) tag += "+slash" + std::to_string(slash);
  if (sync) tag += "+sync";
  if (bf != "off") tag += "+bf" + bf;
  if (fm_sched) tag += std::string("+fm") + (fm_sched == 1 ? "fine" : "coarse") + std::to_string(fm_limit);
  if (domain_order == "community") tag += "+dcommunity";
  else if (domains > 1) tag += "+d" + std::to_string(domains) + domain_order + "L" + std::to_string(local_levels);
  if (fm_ranks > 1) tag += "+ranks" + std::to_string(fm_ranks);
  if (diff > 0) tag += "+diff" + std::to_string(diff);
  if (star == 1) tag += "+star";
  else if (star > 1) tag += "+star" + std::to_string(star);
  if (groups > 0) tag += "+groups" + std::to_string(groups);
  char row[1280];
  std::snprintf(
      row, sizeof(row),
      "%s,%d,%d,%s,%ld,%.6f,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%lld,%d,%d,"
      "%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%d,%lld",
      stem(mtx).c_str(), k, seed, tag.c_str(), sc.connectivity,
      sc.imbalance,
      stats.coarsest_n, stats.target, stats.init_cut, stats.init_n, ms_total,
      stats.ms_coarsen, stats.ms_contract, stats.ms_init, stats.ms_refine,
      (long long)refine_bytes, stats.owned_gpus_used, stats.owned_mismatches,
      stats.ms_sketch, stats.ms_lsh, stats.ms_netmatch, stats.ms_force_shrink,
      stats.ms_dup_contract, h.nverts, h.nnets, stats.resident_gpus_used,
      stats.resident_mismatches, (long long)stats.resident_round_bytes);
  std::printf("%s\n", row);
  std::fflush(stdout);
  if (groups > 0) {
    long long quota = stats.group_proposed - stats.group_kept - stats.group_gain_conflict;
    if (quota < 0) quota = 0;
    std::fprintf(stderr,
                 "[group-total] matrix=%s seed=%d P=%d proposed=%lld kept=%lld "
                 "rollback=%.4f gain_conflict=%lld lock_drop=%lld\n",
                 stem(mtx).c_str(), seed, groups, (long long)stats.group_proposed,
                 (long long)stats.group_kept,
                 stats.group_proposed > 0 ? (double)quota / (double)stats.group_proposed : 0.0,
                 (long long)stats.group_gain_conflict, (long long)stats.group_lock_drop);
  }
  if (fm_ranks > 1)
    std::fprintf(stderr,
                 "[rank-fm-total] matrix=%s seed=%d P=%d proposed=%lld kept=%lld "
                 "rollback=%.4f boundary=%lld frozen=%lld frozen_share=%.4f\n",
                 stem(mtx).c_str(), seed, fm_ranks, (long long)stats.rank_fm_proposed,
                 (long long)stats.rank_fm_kept,
                 stats.rank_fm_proposed > 0
                     ? 1.0 - (double)stats.rank_fm_kept / (double)stats.rank_fm_proposed
                     : 0.0,
                 (long long)stats.rank_fm_boundary, (long long)stats.rank_fm_frozen,
                 stats.rank_fm_boundary > 0
                     ? (double)stats.rank_fm_frozen / (double)stats.rank_fm_boundary
                     : 0.0);

  if (!csv.empty()) {
    bool exists = false;
    {
      std::ifstream in(csv);
      exists = in.good() && in.peek() != std::char_traits<char>::eof();
    }
    std::ofstream out(csv, std::ios::app);
    if (!out) {
      std::fprintf(stderr, "[pipeline] cannot append %s\n", csv.c_str());
      return 2;
    }
    if (!exists) out << kHeader << "\n";
    out << row << "\n";
  }
  if (!level_csv.empty()) {
    bool exists = false;
    {
      std::ifstream in(level_csv);
      exists = in.good() && in.peek() != std::char_traits<char>::eof();
    }
    std::ofstream out(level_csv, std::ios::app);
    if (out) {
      if (!exists)
        out << "matrix,seed,kind,level,n,nnets,pins,shrink,rating_ms,contract_ms,"
               "boundary,refine_ms,moves\n";
      for (const LevelRow& lv : stats.level_rows) {
        out << stem(mtx) << "," << seed << "," << lv.kind << "," << lv.level << ","
            << lv.n << "," << lv.nnets << "," << lv.pins << "," << lv.shrink << ","
            << lv.rating_ms << "," << lv.contract_ms << "," << lv.boundary << ","
            << lv.refine_ms << "," << lv.moves << "\n";
      }
    }
  }
  if (count_trans) trans_report(stderr);
  return (stats.owned_mismatches || stats.resident_mismatches) ? 1 : 0;
}
