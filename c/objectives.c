/* --- Objectives ----------------------------------------------------------- */

#include <math.h>
#include "objectives.h"

/* Compute the share of the categories of the dataset, one per column
   of the one hot encoding, that no item of the subset covers */
double discreteCoverage (
    const int64_t *members,
    int64_t size,
    const Objective *objective
) {
    int64_t width = objective -> width;
    int64_t *counts = objective -> scratch;
    for (int64_t category = 0; category < width; category++) {
        counts[category] = 0;
    }
    for (int64_t item = 0; item < size; item++) {
        const uint8_t *row = objective -> encoded + members[item] * width;
        for (int64_t category = 0; category < width; category++) {
            counts[category] += row[category];
        }
    }
    int64_t covered = 0;
    for (int64_t category = 0; category < width; category++) {
        covered += counts[category] > 0;
    }
    return 1.0 - (double)covered / (double)width;
}

/* Compute the L1 distance between the dataset's column means, held in
   the constants, and the subset's */
double preserveMean (
    const int64_t *members,
    int64_t size,
    const Objective *objective
) {
    int64_t width = objective -> width;
    double total = 0.0;
    for (int64_t feature = 0; feature < width; feature++) {
        double sum = 0.0;
        for (int64_t item = 0; item < size; item++) {
            sum += objective -> data[members[item] * width + feature];
        }
        total += fabs(objective -> constants[feature] - sum / size);
    }
    return total;
}

/* Compute the L1 distance between the dataset's column ranges, maximum
   to minimum, held in the constants, and the subset's */
double preserveRange (
    const int64_t *members,
    int64_t size,
    const Objective *objective
) {
    int64_t width = objective -> width;
    double total = 0.0;
    for (int64_t feature = 0; feature < width; feature++) {
        double low = objective -> data[members[0] * width + feature];
        double high = low;
        for (int64_t item = 1; item < size; item++) {
            double value = objective -> data[members[item] * width + feature];
            if (value < low) {
                low = value;
            }
            if (value > high) {
                high = value;
            }
        }
        total += fabs(objective -> constants[feature] - (high - low));
    }
    return total;
}
