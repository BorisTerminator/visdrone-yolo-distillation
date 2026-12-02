#ifndef STABILIZER_H
#define STABILIZER_H

/* Measured roll, pitch, yaw [rad] followed by body rates p, q, r [rad/s].
   Collective and motor outputs are normalized thrust in [0, 1].
   Motors: front left (+x,+y), front right, rear right, rear left.
   The caller supplies estimated attitude, fresh inputs and an explicit arm state. */
void stabilize(const float state[6], float collective, int enabled, float motors[4]);

#endif
