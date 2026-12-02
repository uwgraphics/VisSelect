/* --- Greedy Sweep --------------------------------------------------------- */

#include "loss.h"

/* Reports an improving loss, returning 0 to stop the sweep */
typedef int (*Report) (double loss);

int64_t greedy (
    const Loss *loss,
    int64_t *members,
    int64_t size,
    const int64_t *order,
    int64_t outside,
    Report report,
    double *best
);
