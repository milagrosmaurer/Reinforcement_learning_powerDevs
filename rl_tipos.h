#ifndef RL_TIPOS_H
#define RL_TIPOS_H

#include <vector>

#ifndef INF
#define INF 1e20
#endif

struct Transition {
    std::vector<float> state;
    int action = -1;
    std::vector<float> next_state;
    float reward = 0.0f;
    bool terminated = false;
    bool truncated = false;
};

struct Observacion{
    std::vector<float> state;
    float reward = 0.0f;
    bool terminated = false;
    bool truncated = false;
};

#endif
