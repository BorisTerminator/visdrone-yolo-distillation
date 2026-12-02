#include "stabilizer.h"

#include <math.h>

static float clamp(float value, float low, float high)
{
    return value < low ? low : (value > high ? high : value);
}

void stabilize(const float state[6], float collective, int enabled, float motors[4])
{
    for (int i = 0; i < 4; ++i) {
        motors[i] = 0.0f;
    }
    if (!enabled || !isfinite(collective) || collective <= 0.0f) {
        return;
    }
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(state[i])) {
            return;
        }
    }

    const float base = clamp(collective, 0.0f, 1.0f);
    const float roll = clamp(-0.45f * state[0] - 0.075f * state[3], -0.5f, 0.5f);
    const float pitch = clamp(-0.45f * state[1] - 0.075f * state[4], -0.5f, 0.5f);
    const float yaw = clamp(-0.20f * state[2] - 0.035f * state[5], -0.5f, 0.5f);

    motors[0] = clamp(base + roll - pitch + yaw, 0.0f, 1.0f);
    motors[1] = clamp(base - roll - pitch - yaw, 0.0f, 1.0f);
    motors[2] = clamp(base - roll + pitch + yaw, 0.0f, 1.0f);
    motors[3] = clamp(base + roll + pitch - yaw, 0.0f, 1.0f);
}
