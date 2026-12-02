/* --- Objectives ----------------------------------------------------------- */

#include <stdint.h>

typedef struct {
    const double *data;      // the numeric view, n rows by width
    const uint8_t *encoded;  // the one hot view, n rows by width
    int64_t width;           // columns of the view
    const double *constants; // dataset side values to preserve
    int64_t *scratch;        // counting space, at least width long
} Objective;

/* An objective's measure over a subset's members */
typedef double (*Measure) (
    const int64_t *members,
    int64_t size,
    const Objective *objective
);

double discreteCoverage (
    const int64_t *members,
    int64_t size,
    const Objective *objective
);

double preserveMean (
    const int64_t *members,
    int64_t size,
    const Objective *objective
);

double preserveRange (
    const int64_t *members,
    int64_t size,
    const Objective *objective
);
