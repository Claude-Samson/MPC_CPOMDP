#include "interaction/InteractionFactor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace MPC_POMDP::interaction {

    namespace {

        constexpr double kPi = 3.14159265358979323846;

        size_t idx(const ManeuverMode m) {
            return static_cast<size_t>(m);
        }

        // Union-Find helper for exact acyclicity check on undirected factor graph.
        struct DisjointSet {
            std::vector<size_t> parent;
            explicit DisjointSet(size_t n) : parent(n) {
                std::iota(parent.begin(), parent.end(), 0);
            }
            size_t find(size_t x) {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            }
            bool unite(size_t a, size_t b) {
                a = find(a);
                b = find(b);
                if (a == b) return false;
                parent[b] = a;
                return true;
            }
        };

        std::vector<double> sanitizeUnary(const std::vector<double>& phi) {
            std::vector<double> out = phi;
            if (!normalizeProbabilityVector(out)) {
                out.assign(kNumManeuverModes, 1.0 / static_cast<double>(kNumManeuverModes));
            }
            return out;
        }

        AgentIntentBelief makeBeliefRecord(
            const int64_t agent_id,
            const double timestamp,
            std::vector<double> probs
        ) {
            AgentIntentBelief b;
            b.agent_id = agent_id;
            b.timestamp = timestamp;
            b.mode_probabilities = std::move(probs);
            b.valid = b.isValidProbabilityVector(1e-6);
            b.last_outcome = BeliefUpdateOutcome::Updated;
            b.stabilized_mode = b.mapMode();
            return b;
        }

    } // namespace

    // ========================================================================
    // InteractionGraph Helpers
    // ========================================================================

    bool InteractionGraph::computeIsAcyclic() const {
        const size_t n = nodes.size();
        if (edges.empty()) return true;
        if (edges.size() >= n) return false;
        DisjointSet dsu(n);
        for (const auto& e : edges) {
            if (e.node_i >= n || e.node_j >= n || e.node_i == e.node_j) {
                return false;
            }
            if (!dsu.unite(e.node_i, e.node_j)) {
                return false; // Cycle found
            }
        }
        return true;
    }

    size_t InteractionGraph::estimatedFactorizedBytes() const {
        const size_t unary_bytes = nodes.size() * kNumManeuverModes * sizeof(double);
        // Each edge stores a 6x6 potential plus 2 directed length-6 BP messages
        const size_t edge_bytes = edges.size() * (kNumManeuverModes * kNumManeuverModes + 2 * kNumManeuverModes) * sizeof(double);
        return unary_bytes + edge_bytes;
    }

    uint64_t InteractionGraph::exactJointStateCount() const {
        if (nodes.size() > 10) return 0; // Overflow guard
        uint64_t total = 1;
        for (size_t i = 0; i < nodes.size(); ++i) {
            total *= static_cast<uint64_t>(kNumManeuverModes);
        }
        return total;
    }

    // ========================================================================
    // FactorizedBeliefEstimator
    // ========================================================================

    FactorizedBeliefEstimator::FactorizedBeliefEstimator(const FactorizedBeliefConfig& config) {
        setConfig(config);
    }

    void FactorizedBeliefEstimator::setConfig(const FactorizedBeliefConfig& config) {
        if (!std::isfinite(config.max_pair_distance_m) || config.max_pair_distance_m <= 0.0 ||
            !std::isfinite(config.factor_temperature) || config.factor_temperature < 0.0 ||
            config.max_iterations < 1 ||
            !std::isfinite(config.convergence_tol) || config.convergence_tol <= 0.0 ||
            !std::isfinite(config.damping) || config.damping <= 0.0 || config.damping > 1.0) {
            throw std::invalid_argument("Invalid FactorizedBeliefConfig parameters");
        }
        config_ = config;
    }

    PairwiseFactorEdge FactorizedBeliefEstimator::makePairwiseFactor(
        const size_t node_i,
        const size_t node_j,
        const int64_t agent_id_i,
        const int64_t agent_id_j,
        const PairwiseRelationType relation,
        const double coupling_strength,
        const double priority_bias_i
    ) const {
        PairwiseFactorEdge edge;
        edge.node_i = node_i;
        edge.node_j = node_j;
        edge.agent_id_i = agent_id_i;
        edge.agent_id_j = agent_id_j;
        edge.relation = relation;
        edge.coupling_strength = std::clamp(coupling_strength, 0.0, 1.0);

        std::array<std::array<double, kNumManeuverModes>, kNumManeuverModes> log_pot{};
        const double bias = std::clamp(priority_bias_i, -1.0, 1.0);

        switch (relation) {
            case PairwiseRelationType::CarFollowing: {
                // Directed: node_i is FOLLOWER, node_j is LEADER
                // Leader Brake -> Follower strongly favors Brake/Yield, disfavors Accelerate
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::Brake)]      = +1.6;
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::Brake)]      = +0.9;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Brake)] = -1.8;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Brake)]   = -0.6;
                // Leader Yield -> Follower favors Yield/Brake, disfavors Accelerate
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::Yield)]      = +1.0;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::Yield)]      = +0.7;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Yield)] = -1.1;
                // Leader KeepLane -> Follower favors KeepLane
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::KeepLane)] = +0.5;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::KeepLane)]    = -0.3;
                // Leader Accelerate -> Follower favors Accelerate/KeepLane
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Accelerate)] = +0.8;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Accelerate)]   = +0.4;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::Accelerate)]      = -0.6;
                break;
            }

            case PairwiseRelationType::ConflictZone: {
                // Mutual-exclusion coordination at shared intersection / conflict zone
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Accelerate)] = -1.8;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::KeepLane)]   = -1.3;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Accelerate)]   = -1.3;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::KeepLane)]     = -1.0;

                // Complementary Yield/Brake vs Proceed(Accelerate/KeepLane)
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::Accelerate)] = +1.3 - 0.4 * bias;
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::KeepLane)]   = +1.1 - 0.4 * bias;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::Accelerate)] = +1.0 - 0.3 * bias;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::KeepLane)]   = +0.8 - 0.3 * bias;

                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Yield)] = +1.3 + 0.4 * bias;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Yield)]   = +1.1 + 0.4 * bias;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Brake)] = +1.0 + 0.3 * bias;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Brake)]   = +0.8 + 0.3 * bias;
                break;
            }

            case PairwiseRelationType::MergeGap: {
                // Adjacent-lane merge negotiation: both merging into same gap penalized
                log_pot[idx(ManeuverMode::Merge)][idx(ManeuverMode::Merge)]      = -1.7;
                log_pot[idx(ManeuverMode::Merge)][idx(ManeuverMode::Yield)]      = +1.2 + 0.3 * bias;
                log_pot[idx(ManeuverMode::Merge)][idx(ManeuverMode::Brake)]      = +0.9 + 0.3 * bias;
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::Merge)]      = +1.2 - 0.3 * bias;
                log_pot[idx(ManeuverMode::Brake)][idx(ManeuverMode::Merge)]      = +0.9 - 0.3 * bias;
                log_pot[idx(ManeuverMode::Merge)][idx(ManeuverMode::Accelerate)] = -0.9;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Merge)] = -0.9;
                break;
            }

            case PairwiseRelationType::OncomingYield: {
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Accelerate)] = -1.4;
                log_pot[idx(ManeuverMode::Merge)][idx(ManeuverMode::Accelerate)]      = -1.3;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Merge)]      = -1.3;
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::KeepLane)]        = +1.0 - 0.3 * bias;
                log_pot[idx(ManeuverMode::KeepLane)][idx(ManeuverMode::Yield)]        = +1.0 + 0.3 * bias;
                log_pot[idx(ManeuverMode::Yield)][idx(ManeuverMode::Accelerate)]      = +1.1 - 0.3 * bias;
                log_pot[idx(ManeuverMode::Accelerate)][idx(ManeuverMode::Yield)]      = +1.1 + 0.3 * bias;
                break;
            }
        }

        const double scale = edge.coupling_strength * config_.factor_temperature;
        for (size_t r = 0; r < kNumManeuverModes; ++r) {
            for (size_t c = 0; c < kNumManeuverModes; ++c) {
                const double scaled = std::clamp(log_pot[r][c] * scale, -6.0, 6.0);
                edge.psi[r][c] = std::exp(scaled);
            }
        }
        return edge;
    }

    InteractionGraph FactorizedBeliefEstimator::buildInteractionGraph(
        const InteractionScene& scene,
        const std::vector<AgentKinematicState>& selected_agents,
        const std::vector<AgentIntentBelief>& unary_beliefs
    ) const {
        InteractionGraph graph;
        graph.timestamp = scene.timestamp;
        const size_t K = selected_agents.size();
        graph.nodes.reserve(K);

        for (size_t i = 0; i < K; ++i) {
            UnaryFactor uf;
            uf.agent_id = selected_agents[i].id;
            if (i < unary_beliefs.size() && unary_beliefs[i].agent_id == selected_agents[i].id) {
                uf.phi = sanitizeUnary(unary_beliefs[i].mode_probabilities);
            } else {
                // Search by agent_id if ordering differs
                bool found = false;
                for (const auto& ub : unary_beliefs) {
                    if (ub.agent_id == selected_agents[i].id) {
                        uf.phi = sanitizeUnary(ub.mode_probabilities);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    uf.phi.assign(kNumManeuverModes, 1.0 / static_cast<double>(kNumManeuverModes));
                }
            }
            graph.nodes.push_back(std::move(uf));
        }

        if (K < 2) {
            graph.is_acyclic = true;
            return graph;
        }

        std::vector<PairwiseFactorEdge> candidate_edges;
        const double ego_h = scene.road.ego_lane_heading;
        const double cos_e = std::cos(ego_h);
        const double sin_e = std::sin(ego_h);
        const double lane_w = std::max(2.0, scene.road.lane_width);

        for (size_t u = 0; u < K; ++u) {
            const auto& au = selected_agents[u];
            if (!au.hasCompleteKinematics()) continue;
            for (size_t v = u + 1; v < K; ++v) {
                const auto& av = selected_agents[v];
                if (!av.hasCompleteKinematics()) continue;

                const double dx = av.x - au.x;
                const double dy = av.y - au.y;
                const double dist = std::hypot(dx, dy);
                if (dist > config_.max_pair_distance_m) continue;

                const double hdiff = std::fabs(wrapAngleRad(*au.yaw - *av.yaw));

                // 1) Shared conflict zone check (crossing/conflicting agents near same zone)
                bool shared_zone = false;
                double min_zone_dist = std::numeric_limits<double>::infinity();
                for (const auto& z : scene.conflict_zones) {
                    const double du = z.distanceToPoint(au.x, au.y);
                    const double dv = z.distanceToPoint(av.x, av.y);
                    if (du <= config_.conflict_zone_range_m && dv <= config_.conflict_zone_range_m) {
                        shared_zone = true;
                        min_zone_dist = std::min(min_zone_dist, 0.5 * (du + dv));
                    }
                }

                if (shared_zone && hdiff > 0.20 * kPi) {
                    const double strength = std::clamp(
                        1.0 - min_zone_dist / config_.conflict_zone_range_m, 0.15, 1.0
                    );
                    if (strength >= config_.min_edge_strength) {
                        candidate_edges.push_back(makePairwiseFactor(
                            u, v, au.id, av.id, PairwiseRelationType::ConflictZone, strength
                        ));
                    }
                    continue;
                }

                // 2) Co-directional: CarFollowing or MergeGap
                if (hdiff <= 0.30 * kPi) {
                    const double lon_uv = dx * cos_e + dy * sin_e;
                    const double lat_uv = std::fabs(-dx * sin_e + dy * cos_e);

                    if (lat_uv <= 0.55 * lane_w && std::fabs(lon_uv) <= config_.car_following_max_gap_m) {
                        // Directed edge: follower -> leader
                        const size_t follower = (lon_uv >= 0.0) ? u : v;
                        const size_t leader   = (lon_uv >= 0.0) ? v : u;
                        const double strength = std::clamp(
                            1.0 - std::fabs(lon_uv) / config_.car_following_max_gap_m, 0.15, 1.0
                        );
                        if (strength >= config_.min_edge_strength) {
                            candidate_edges.push_back(makePairwiseFactor(
                                follower, leader,
                                selected_agents[follower].id, selected_agents[leader].id,
                                PairwiseRelationType::CarFollowing, strength
                            ));
                        }
                    } else if (lat_uv > 0.55 * lane_w && lat_uv <= 1.8 * lane_w &&
                               std::fabs(lon_uv) <= config_.merge_max_lon_gap_m) {
                        const double strength = std::clamp(
                            1.0 - std::fabs(lon_uv) / config_.merge_max_lon_gap_m, 0.15, 1.0
                        );
                        if (strength >= config_.min_edge_strength) {
                            candidate_edges.push_back(makePairwiseFactor(
                                u, v, au.id, av.id, PairwiseRelationType::MergeGap, strength
                            ));
                        }
                    }
                } else if (hdiff > 0.75 * kPi) {
                    // 3) Opposite-direction negotiation
                    const double strength = std::clamp(1.0 - dist / config_.max_pair_distance_m, 0.15, 1.0);
                    if (strength >= config_.min_edge_strength) {
                        candidate_edges.push_back(makePairwiseFactor(
                            u, v, au.id, av.id, PairwiseRelationType::OncomingYield, strength
                        ));
                    }
                }
            }
        }

        // Enforce deterministic sparse degree bound (max_edges_per_node), keeping strongest edges
        std::stable_sort(candidate_edges.begin(), candidate_edges.end(), [](const auto& a, const auto& b) {
            if (std::fabs(a.coupling_strength - b.coupling_strength) > 1e-12) {
                return a.coupling_strength > b.coupling_strength;
            }
            if (a.agent_id_i != b.agent_id_i) return a.agent_id_i < b.agent_id_i;
            return a.agent_id_j < b.agent_id_j;
        });

        std::vector<size_t> degree(K, 0);
        for (const auto& e : candidate_edges) {
            if (degree[e.node_i] < config_.max_edges_per_node &&
                degree[e.node_j] < config_.max_edges_per_node) {
                graph.edges.push_back(e);
                ++degree[e.node_i];
                ++degree[e.node_j];
            }
        }

        graph.is_acyclic = graph.computeIsAcyclic();
        return graph;
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::infer(const InteractionGraph& graph) const {
        return infer(graph, config_.method);
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::infer(
        const InteractionGraph& graph,
        const FactorInferenceMethod method_override
    ) const {
        switch (method_override) {
            case FactorInferenceMethod::Independent:
                return runIndependent(graph);
            case FactorInferenceMethod::DampedBeliefPropagation:
                return runDampedBP(graph);
            case FactorInferenceMethod::MeanField:
                return runMeanField(graph);
            case FactorInferenceMethod::ExactJointOracle:
                return computeExactJointOracle(graph);
        }
        return runIndependent(graph);
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::runIndependent(const InteractionGraph& graph) const {
        const auto t0 = std::chrono::steady_clock::now();
        FactorizedBeliefResult res;
        res.timestamp = graph.timestamp;
        res.marginals.reserve(graph.nodes.size());

        for (const auto& node : graph.nodes) {
            res.marginals.push_back(makeBeliefRecord(node.agent_id, graph.timestamp, sanitizeUnary(node.phi)));
        }

        const auto t1 = std::chrono::steady_clock::now();
        res.stats.method = FactorInferenceMethod::Independent;
        res.stats.used_pairwise_factors = false;
        res.stats.is_acyclic_graph = graph.computeIsAcyclic();
        res.stats.is_exact = graph.edges.empty();
        res.stats.converged = true;
        res.stats.num_agents = graph.numNodes();
        res.stats.num_edges = graph.numEdges();
        res.stats.iterations = 0;
        res.stats.final_residual = 0.0;
        res.stats.inference_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.stats.factorized_memory_bytes = graph.estimatedFactorizedBytes();
        res.stats.exact_joint_states = graph.exactJointStateCount();
        res.stats.approximation_summary = graph.edges.empty()
            ? "Independent exact (interaction graph has 0 pairwise edges)"
            : "Independent agent approximation (pairwise interaction factors ignored)";
        return res;
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::runDampedBP(const InteractionGraph& graph) const {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t K = graph.numNodes();
        const size_t E = graph.numEdges();

        if (E == 0) {
            FactorizedBeliefResult res = runIndependent(graph);
            res.stats.method = FactorInferenceMethod::DampedBeliefPropagation;
            res.stats.approximation_summary = "Factorized Belief degenerate to independent (0 pairwise edges)";
            return res;
        }

        std::vector<std::vector<double>> unary(K);
        for (size_t i = 0; i < K; ++i) {
            unary[i] = sanitizeUnary(graph.nodes[i].phi);
        }

        // Adjacency list: for each node u, list of (edge_index, is_u_node_i)
        std::vector<std::vector<std::pair<size_t, bool>>> adj(K);
        for (size_t e = 0; e < E; ++e) {
            const auto& edge = graph.edges[e];
            if (edge.node_i >= K || edge.node_j >= K || !edge.isStrictlyPositiveFinite()) {
                throw std::invalid_argument("InteractionGraph contains invalid edge indices or non-positive psi");
            }
            adj[edge.node_i].emplace_back(e, true);
            adj[edge.node_j].emplace_back(e, false);
        }

        // Directed messages: msg_i_to_j[e][z_j] and msg_j_to_i[e][z_i]
        using Msg = std::array<double, kNumManeuverModes>;
        Msg uniform_msg;
        uniform_msg.fill(1.0 / static_cast<double>(kNumManeuverModes));
        std::vector<Msg> msg_i_to_j(E, uniform_msg);
        std::vector<Msg> msg_j_to_i(E, uniform_msg);
        std::vector<Msg> next_i_to_j(E, uniform_msg);
        std::vector<Msg> next_j_to_i(E, uniform_msg);

        auto computeCavity = [&](const size_t node, const size_t exclude_edge) {
            std::array<double, kNumManeuverModes> cav{};
            for (size_t z = 0; z < kNumManeuverModes; ++z) {
                cav[z] = unary[node][z];
            }
            for (const auto& [e_idx, is_node_i] : adj[node]) {
                if (e_idx == exclude_edge) continue;
                const Msg& incoming = is_node_i ? msg_j_to_i[e_idx] : msg_i_to_j[e_idx];
                for (size_t z = 0; z < kNumManeuverModes; ++z) {
                    cav[z] *= incoming[z];
                }
            }
            // Renormalize cavity for numerical stability
            double s = 0.0;
            for (double v : cav) s += v;
            if (s > 0.0) {
                for (double& v : cav) v /= s;
            }
            return cav;
        };

        int iter = 0;
        double residual = std::numeric_limits<double>::infinity();
        const double eta = config_.damping;

        for (iter = 1; iter <= config_.max_iterations; ++iter) {
            residual = 0.0;

            for (size_t e = 0; e < E; ++e) {
                const auto& edge = graph.edges[e];
                const auto cav_i = computeCavity(edge.node_i, e);
                const auto cav_j = computeCavity(edge.node_j, e);

                // Message i -> j: sum_{z_i} cav_i(z_i) * psi(z_i, z_j)
                Msg raw_ij{};
                double sum_ij = 0.0;
                for (size_t zj = 0; zj < kNumManeuverModes; ++zj) {
                    double acc = 0.0;
                    for (size_t zi = 0; zi < kNumManeuverModes; ++zi) {
                        acc += cav_i[zi] * edge.psi[zi][zj];
                    }
                    raw_ij[zj] = acc;
                    sum_ij += acc;
                }
                if (sum_ij > 0.0) {
                    for (double& v : raw_ij) v /= sum_ij;
                } else {
                    raw_ij = uniform_msg;
                }

                // Message j -> i: sum_{z_j} cav_j(z_j) * psi(z_i, z_j)
                Msg raw_ji{};
                double sum_ji = 0.0;
                for (size_t zi = 0; zi < kNumManeuverModes; ++zi) {
                    double acc = 0.0;
                    for (size_t zj = 0; zj < kNumManeuverModes; ++zj) {
                        acc += cav_j[zj] * edge.psi[zi][zj];
                    }
                    raw_ji[zi] = acc;
                    sum_ji += acc;
                }
                if (sum_ji > 0.0) {
                    for (double& v : raw_ji) v /= sum_ji;
                } else {
                    raw_ji = uniform_msg;
                }

                for (size_t z = 0; z < kNumManeuverModes; ++z) {
                    next_i_to_j[e][z] = (1.0 - eta) * msg_i_to_j[e][z] + eta * raw_ij[z];
                    next_j_to_i[e][z] = (1.0 - eta) * msg_j_to_i[e][z] + eta * raw_ji[z];
                    residual = std::max(residual, std::fabs(next_i_to_j[e][z] - msg_i_to_j[e][z]));
                    residual = std::max(residual, std::fabs(next_j_to_i[e][z] - msg_j_to_i[e][z]));
                }
            }

            msg_i_to_j.swap(next_i_to_j);
            msg_j_to_i.swap(next_j_to_i);

            if (residual <= config_.convergence_tol) {
                break;
            }
        }

        // Compute node marginals
        FactorizedBeliefResult res;
        res.timestamp = graph.timestamp;
        res.marginals.reserve(K);
        for (size_t u = 0; u < K; ++u) {
            std::vector<double> marg(unary[u].begin(), unary[u].end());
            for (const auto& [e_idx, is_node_i] : adj[u]) {
                const Msg& incoming = is_node_i ? msg_j_to_i[e_idx] : msg_i_to_j[e_idx];
                for (size_t z = 0; z < kNumManeuverModes; ++z) {
                    marg[z] *= incoming[z];
                }
            }
            if (!normalizeProbabilityVector(marg)) {
                marg = unary[u];
            }
            res.marginals.push_back(makeBeliefRecord(graph.nodes[u].agent_id, graph.timestamp, std::move(marg)));
        }

        // Compute pairwise edge marginals
        res.pairwise_marginals.reserve(E);
        for (size_t e = 0; e < E; ++e) {
            const auto& edge = graph.edges[e];
            const auto cav_i = computeCavity(edge.node_i, e);
            const auto cav_j = computeCavity(edge.node_j, e);

            PairwiseMarginal pm;
            pm.node_i = edge.node_i;
            pm.node_j = edge.node_j;
            pm.agent_id_i = edge.agent_id_i;
            pm.agent_id_j = edge.agent_id_j;
            double z_edge = 0.0;
            for (size_t zi = 0; zi < kNumManeuverModes; ++zi) {
                for (size_t zj = 0; zj < kNumManeuverModes; ++zj) {
                    const double val = cav_i[zi] * cav_j[zj] * edge.psi[zi][zj];
                    pm.joint_probs[zi][zj] = val;
                    z_edge += val;
                }
            }
            if (z_edge > 0.0) {
                for (size_t zi = 0; zi < kNumManeuverModes; ++zi) {
                    for (size_t zj = 0; zj < kNumManeuverModes; ++zj) {
                        pm.joint_probs[zi][zj] /= z_edge;
                    }
                }
            }
            res.pairwise_marginals.push_back(pm);
        }

        const auto t1 = std::chrono::steady_clock::now();
        const bool acyclic = graph.computeIsAcyclic();
        res.stats.method = FactorInferenceMethod::DampedBeliefPropagation;
        res.stats.used_pairwise_factors = true;
        res.stats.is_acyclic_graph = acyclic;
        res.stats.converged = (residual <= config_.convergence_tol);
        res.stats.is_exact = (acyclic && res.stats.converged);
        res.stats.num_agents = K;
        res.stats.num_edges = E;
        res.stats.iterations = std::min(iter, config_.max_iterations);
        res.stats.final_residual = residual;
        res.stats.inference_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.stats.factorized_memory_bytes = graph.estimatedFactorizedBytes();
        res.stats.exact_joint_states = graph.exactJointStateCount();
        res.stats.approximation_summary = acyclic
            ? "Factorized Belief with pairwise factors (tree/forest Sum-Product BP: exact)"
            : "Factorized Belief with pairwise factors (cyclic Loopy BP: approximate inference, not exact joint)";
        return res;
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::runMeanField(const InteractionGraph& graph) const {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t K = graph.numNodes();
        const size_t E = graph.numEdges();

        if (E == 0) {
            FactorizedBeliefResult res = runIndependent(graph);
            res.stats.method = FactorInferenceMethod::MeanField;
            return res;
        }

        std::vector<std::vector<double>> unary(K);
        std::vector<std::vector<double>> q(K);
        for (size_t i = 0; i < K; ++i) {
            unary[i] = sanitizeUnary(graph.nodes[i].phi);
            q[i] = unary[i];
        }

        std::vector<std::vector<std::pair<size_t, bool>>> adj(K);
        for (size_t e = 0; e < E; ++e) {
            const auto& edge = graph.edges[e];
            if (edge.node_i >= K || edge.node_j >= K || !edge.isStrictlyPositiveFinite()) {
                throw std::invalid_argument("InteractionGraph contains invalid edge indices or non-positive psi");
            }
            adj[edge.node_i].emplace_back(e, true);
            adj[edge.node_j].emplace_back(e, false);
        }

        // Sequential Coordinate Ascent Variational Inference (CAVI / Gauss-Seidel):
        // Updating q[u] in-place to the exact block minimizer of KL(q || p) monotonically
        // decreases the variational free energy and eliminates synchronous 2-cycle oscillations
        // on repulsive/competitive factor graphs (e.g. ConflictZone triangles).
        int iter = 0;
        double residual = std::numeric_limits<double>::infinity();

        for (iter = 1; iter <= config_.max_iterations; ++iter) {
            residual = 0.0;

            for (size_t u = 0; u < K; ++u) {
                std::array<double, kNumManeuverModes> log_q{};
                double max_lq = -std::numeric_limits<double>::infinity();

                for (size_t zu = 0; zu < kNumManeuverModes; ++zu) {
                    if (unary[u][zu] <= 0.0) {
                        log_q[zu] = -std::numeric_limits<double>::infinity();
                        continue;
                    }
                    double val = std::log(unary[u][zu]);
                    for (const auto& [e_idx, is_node_i] : adj[u]) {
                        const auto& edge = graph.edges[e_idx];
                        const size_t nbr = is_node_i ? edge.node_j : edge.node_i;
                        for (size_t zv = 0; zv < kNumManeuverModes; ++zv) {
                            const double psi_val = is_node_i ? edge.psi[zu][zv] : edge.psi[zv][zu];
                            val += q[nbr][zv] * std::log(psi_val);
                        }
                    }
                    log_q[zu] = val;
                    max_lq = std::max(max_lq, val);
                }

                std::vector<double> raw(kNumManeuverModes, 0.0);
                for (size_t zu = 0; zu < kNumManeuverModes; ++zu) {
                    if (std::isfinite(log_q[zu])) {
                        raw[zu] = std::exp(log_q[zu] - max_lq);
                    }
                }
                if (!normalizeProbabilityVector(raw)) {
                    raw = unary[u];
                }

                for (size_t zu = 0; zu < kNumManeuverModes; ++zu) {
                    residual = std::max(residual, std::fabs(raw[zu] - q[u][zu]));
                    q[u][zu] = raw[zu];
                }
            }

            if (residual <= config_.convergence_tol) {
                break;
            }
        }

        FactorizedBeliefResult res;
        res.timestamp = graph.timestamp;
        res.marginals.reserve(K);
        for (size_t u = 0; u < K; ++u) {
            normalizeProbabilityVector(q[u]);
            res.marginals.push_back(makeBeliefRecord(graph.nodes[u].agent_id, graph.timestamp, std::move(q[u])));
        }

        const auto t1 = std::chrono::steady_clock::now();
        res.stats.method = FactorInferenceMethod::MeanField;
        res.stats.used_pairwise_factors = true;
        res.stats.is_acyclic_graph = graph.computeIsAcyclic();
        res.stats.is_exact = false;
        res.stats.converged = (residual <= config_.convergence_tol);
        res.stats.num_agents = K;
        res.stats.num_edges = E;
        res.stats.iterations = std::min(iter, config_.max_iterations);
        res.stats.final_residual = residual;
        res.stats.inference_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.stats.factorized_memory_bytes = graph.estimatedFactorizedBytes();
        res.stats.exact_joint_states = graph.exactJointStateCount();
        res.stats.approximation_summary = "Factorized Belief with pairwise factors (Mean-Field variational approximation)";
        return res;
    }

    FactorizedBeliefResult FactorizedBeliefEstimator::computeExactJointOracle(const InteractionGraph& graph) const {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t K = graph.numNodes();
        const size_t E = graph.numEdges();

        if (K > 5) {
            throw std::invalid_argument("computeExactJointOracle supports K <= 5 only (6^K exponential growth)");
        }

        std::vector<std::vector<double>> unary(K);
        for (size_t i = 0; i < K; ++i) {
            unary[i] = sanitizeUnary(graph.nodes[i].phi);
        }
        for (const auto& edge : graph.edges) {
            if (edge.node_i >= K || edge.node_j >= K || !edge.isStrictlyPositiveFinite()) {
                throw std::invalid_argument("InteractionGraph contains invalid edge indices or non-positive psi");
            }
        }

        const uint64_t total_states = graph.exactJointStateCount();
        std::vector<double> log_weights(static_cast<size_t>(total_states), -std::numeric_limits<double>::infinity());
        double max_lw = -std::numeric_limits<double>::infinity();

        std::vector<size_t> assign(K, 0);
        for (uint64_t code = 0; code < total_states; ++code) {
            uint64_t tmp = code;
            for (size_t i = 0; i < K; ++i) {
                assign[i] = static_cast<size_t>(tmp % kNumManeuverModes);
                tmp /= kNumManeuverModes;
            }

            double lw = 0.0;
            bool possible = true;
            for (size_t i = 0; i < K; ++i) {
                const double p = unary[i][assign[i]];
                if (p <= 0.0) {
                    possible = false;
                    break;
                }
                lw += std::log(p);
            }
            if (!possible) continue;

            for (const auto& edge : graph.edges) {
                lw += std::log(edge.psi[assign[edge.node_i]][assign[edge.node_j]]);
            }
            log_weights[static_cast<size_t>(code)] = lw;
            if (lw > max_lw) max_lw = lw;
        }

        std::vector<std::vector<double>> marg(K, std::vector<double>(kNumManeuverModes, 0.0));
        std::vector<PairwiseMarginal> pair_margs(E);
        for (size_t e = 0; e < E; ++e) {
            pair_margs[e].node_i = graph.edges[e].node_i;
            pair_margs[e].node_j = graph.edges[e].node_j;
            pair_margs[e].agent_id_i = graph.edges[e].agent_id_i;
            pair_margs[e].agent_id_j = graph.edges[e].agent_id_j;
        }

        double Z = 0.0;
        for (uint64_t code = 0; code < total_states; ++code) {
            const double lw = log_weights[static_cast<size_t>(code)];
            if (!std::isfinite(lw)) continue;
            const double w = std::exp(lw - max_lw);
            Z += w;

            uint64_t tmp = code;
            for (size_t i = 0; i < K; ++i) {
                assign[i] = static_cast<size_t>(tmp % kNumManeuverModes);
                tmp /= kNumManeuverModes;
                marg[i][assign[i]] += w;
            }
            for (size_t e = 0; e < E; ++e) {
                pair_margs[e].joint_probs[assign[graph.edges[e].node_i]][assign[graph.edges[e].node_j]] += w;
            }
        }

        FactorizedBeliefResult res;
        res.timestamp = graph.timestamp;
        res.marginals.reserve(K);
        for (size_t i = 0; i < K; ++i) {
            if (Z > 0.0) {
                for (double& v : marg[i]) v /= Z;
            } else {
                marg[i] = unary[i];
            }
            res.marginals.push_back(makeBeliefRecord(graph.nodes[i].agent_id, graph.timestamp, std::move(marg[i])));
        }
        if (Z > 0.0) {
            for (auto& pm : pair_margs) {
                for (size_t r = 0; r < kNumManeuverModes; ++r) {
                    for (size_t c = 0; c < kNumManeuverModes; ++c) {
                        pm.joint_probs[r][c] /= Z;
                    }
                }
            }
        }
        res.pairwise_marginals = std::move(pair_margs);

        const auto t1 = std::chrono::steady_clock::now();
        res.stats.method = FactorInferenceMethod::ExactJointOracle;
        res.stats.used_pairwise_factors = (E > 0);
        res.stats.is_acyclic_graph = graph.computeIsAcyclic();
        res.stats.is_exact = true;
        res.stats.converged = true;
        res.stats.num_agents = K;
        res.stats.num_edges = E;
        res.stats.iterations = 1;
        res.stats.final_residual = 0.0;
        res.stats.inference_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.stats.factorized_memory_bytes = static_cast<size_t>(total_states) * sizeof(double);
        res.stats.exact_joint_states = total_states;
        res.stats.approximation_summary = "Exact joint enumeration oracle over all |Z|^K configurations";
        return res;
    }

    BeliefApproximationError computeApproximationError(
        const FactorizedBeliefResult& approx_result,
        const FactorizedBeliefResult& exact_oracle
    ) {
        BeliefApproximationError err;
        const size_t K = std::min(approx_result.marginals.size(), exact_oracle.marginals.size());
        if (K == 0) return err;

        err.per_agent_tv.resize(K, 0.0);
        double sum_tv = 0.0;
        double sum_kl = 0.0;

        for (size_t i = 0; i < K; ++i) {
            const auto& p_approx = approx_result.marginals[i].mode_probabilities;
            const auto& p_exact = exact_oracle.marginals[i].mode_probabilities;
            double l1 = 0.0;
            double kl = 0.0;
            for (size_t z = 0; z < kNumManeuverModes; ++z) {
                const double pe = p_exact[z];
                const double pa = p_approx[z];
                const double diff = std::fabs(pa - pe);
                l1 += diff;
                err.max_abs_diff = std::max(err.max_abs_diff, diff);
                if (pe > 1e-15) {
                    kl += pe * std::log(pe / std::max(1e-15, pa));
                }
            }
            const double tv = 0.5 * l1;
            err.per_agent_tv[i] = tv;
            err.max_tv_distance = std::max(err.max_tv_distance, tv);
            err.max_kl_divergence = std::max(err.max_kl_divergence, std::max(0.0, kl));
            sum_tv += tv;
            sum_kl += std::max(0.0, kl);
        }

        err.mean_tv_distance = sum_tv / static_cast<double>(K);
        err.mean_kl_divergence = sum_kl / static_cast<double>(K);
        return err;
    }

} // namespace MPC_POMDP::interaction
