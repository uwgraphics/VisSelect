/* --- Loss ------------------------------------------------------------------ */

#include <math.h>
#include "loss.h"

/* Compute the scalarized loss of the subset */
double evaluate (
    const Loss *loss,
    const int64_t *members,
    int64_t size
) {
    double total = loss -> maximum ? -INFINITY : 0.0;
    for (int64_t index = 0; index < loss -> count; index++) {
        double value = loss -> measures[index](
            members, size, &loss -> objectives[index]);
        if (loss -> utopia != 0) {
            value = (value - loss -> utopia[index])
                  / (loss -> nadir[index] - loss -> utopia[index]);
        }
        value *= loss -> weights[index];
        if (loss -> maximum) {
            total = value > total ? value : total;
        } else {
            total += value;
        }
    }
    return total;
}
