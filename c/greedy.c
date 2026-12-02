/* --- Greedy Sweep --------------------------------------------------------- */

#include "greedy.h"

/* Run the fixed size greedy algorithm */
int64_t greedy (
    const Loss *loss,
    int64_t *members,
    int64_t size,
    const int64_t *order,
    int64_t outside,
    Report report,
    double *best
) {
    double current = evaluate(loss, members, size);
    int64_t evaluations = 1;
    if (!report(current)) {
        *best = current;
        return evaluations;
    }

    for (int64_t next = 0; next < outside; next++) {
        int64_t item = order[next];
        double bestLoss = current;
        int64_t bestPosition = -1;

        // try swapping the item with each member, reverting after each
        for (int64_t position = 0; position < size; position++) {
            int64_t member = members[position];
            members[position] = item;
            double swapLoss = evaluate(loss, members, size);
            evaluations++;
            members[position] = member;
            if (swapLoss < bestLoss) {
                bestLoss = swapLoss;
                bestPosition = position;
            }
        }

        // keep the best swap if it improved on the current subset
        if (bestPosition >= 0) {
            members[bestPosition] = item;
            current = bestLoss;
            if (!report(current)) {
                break;
            }
        }
    }
    *best = current;
    return evaluations;
}
