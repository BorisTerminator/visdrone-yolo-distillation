#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "stabilizer.h"

int main(void)
{
    const float tilted[6] = {0.2f, 0, 0, 0, 0, 0};
    const float invalid[6] = {NAN, 0, 0, 0, 0, 0};
    float outputs[4];

    stabilize(tilted, 0.5f, 1, outputs);
    assert(outputs[0] < outputs[1] && outputs[3] < outputs[2]);

    stabilize(invalid, 0.5f, 1, outputs);
    for (int i = 0; i < 4; ++i) {
        assert(outputs[i] == 0);
    }

    puts("RV64GC: roll response and invalid-sample cutoff passed");
    return 0;
}
