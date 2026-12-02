/* --- Loss ------------------------------------------------------------------ */

#include "objectives.h"

/* A loss over a subset: the objectives' measures and bound data, the
   scalarization's weights and combiner, and the bounds normalizing
   each measure when they are given */
typedef struct {
    const Measure *measures;
    const Objective *objectives;
    int64_t count;
    const double *weights;
    const double *utopia;
    const double *nadir;
    int maximum;
} Loss;

double evaluate (
    const Loss *loss,
    const int64_t *members,
    int64_t size
);
