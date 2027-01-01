#ifndef MPC_POMDP_DECISION_BEHAVIOR_ACTION_HEADER_FILE
#define MPC_POMDP_DECISION_BEHAVIOR_ACTION_HEADER_FILE

#include <cstddef>

namespace MPC_POMDP::decision {

    /**
     * @brief Finite, interpretable behavior-level ego actions for Multi-Agent C-POMDP MPC.
     *
     * Plain C++17 ABI (no Eigen types exposed).
     */
    enum class EgoBehavior : size_t {
        Keep     = 0,
        Follow   = 1,
        Yield    = 2,
        Proceed  = 3,
        Merge    = 4,
        Overtake = 5,
        Abort    = 6,
        Count    = 7
    };

    constexpr size_t kNumEgoBehaviors = static_cast<size_t>(EgoBehavior::Count);

    inline const char* toString(const EgoBehavior behavior) {
        switch (behavior) {
            case EgoBehavior::Keep:     return "Keep";
            case EgoBehavior::Follow:   return "Follow";
            case EgoBehavior::Yield:    return "Yield";
            case EgoBehavior::Proceed:  return "Proceed";
            case EgoBehavior::Merge:    return "Merge";
            case EgoBehavior::Overtake: return "Overtake";
            case EgoBehavior::Abort:    return "Abort";
            case EgoBehavior::Count:    return "Count";
        }
        return "UnknownEgoBehavior";
    }

} // namespace MPC_POMDP::decision

#endif
