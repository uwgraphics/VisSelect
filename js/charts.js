// The scatterplot of the dataset and the line chart of the loss

import {fitted, tip} from "./fields.js";
import {transformNames, treeNode} from "./transforms.js";

const chart = document.getElementById("chart");
const lossChart = document.getElementById("lossChart");
const lossCharts = document.getElementById("lossCharts");
const sizeChart = document.getElementById("sizeChart");
const plot = document.getElementById("plot");
const xFeature = document.getElementById("xFeature");
const yFeature = document.getElementById("yFeature");
const xAxisField = document.getElementById("xAxisField");
const yAxisField = document.getElementById("yAxisField");
const chartType = document.getElementById("chartType");
const chartOn = document.getElementById("chartOn");
const chartOnField = document.getElementById("chartOnField");
const chartSet = document.getElementById("chartSet");
const chartSetField = document.getElementById("chartSetField");
const chartMarkers = document.getElementById("chartMarkers");
const chartMarkersField = document.getElementById("chartMarkersField");
const lossXAxis = document.getElementById("lossXAxis");
const lossXAxisField = document.getElementById("lossXAxisField");

// what the charts show, kept to redraw them when their space changes size
let data = null; // the loaded dataset as one array of values per feature
let features = []; // the feature names of what the scatterplot shows
let subset = new Set(); // the indices of the items in the selected subset
// the [evaluation, time, loss, size] of each new best subset
let improvements = [];
let sized = false; // whether the subset size varies, charted beside the loss
let terms = []; // the solving loss's terms, for the error markers
let evaluations = 1; // the number of evaluations of the selection so far
let elapsed = 0; // the seconds the selection has run so far

let drawPending = false; // whether a redraw is already waiting for a frame

// the charts styles
const styling = {
    font: "var(--page-font)",
    tickSize: "var(--tick-size)",
    labelFont: "var(--control-font)",
    labelSize: "var(--control-size)",
};

/**
 * Set up the feature dropdowns on the scatterplot's axes and redraw the
 * charts whenever their space on the page changes size
 */
export function setupCharts() {
    fitted(xFeature);
    fitted(yFeature);
    xFeature.addEventListener("change", redraw);
    yFeature.addEventListener("change", redraw);

    fitted(chartType);
    chartType.addEventListener("change", redraw);
    fitted(chartMarkers);
    chartMarkers.title = tip("chartMarkers");
    chartMarkers.addEventListener("change", scheduleDraw);
    fitted(chartSet);
    chartSet.title = tip("chartSet");
    chartSet.addEventListener("change", scheduleDraw);

    // which transform the chart shows, offered once there is more
    // than one, following the transform tree as it changes
    chartOn.append(new Option("data"));
    fitted(chartOn);
    chartOn.addEventListener("change", showTransform);
    document.addEventListener("transformsChanged", () => {
        const names = transformNames();
        chartOnField.hidden = names.length < 2;
        const value = names.includes(chartOn.value) ? chartOn.value : "data";
        chartOn.replaceChildren(...names.map(name => new Option(name)));
        chartOn.value = value;
        // refetch what is shown: it may have just been transformed over
        chartOn.dispatchEvent(new Event("change"));
    });

    // the loss chart's x axis toggles between evaluations and time
    fitted(lossXAxis);
    lossXAxis.addEventListener("change", drawLossChart);

    const resizing = new ResizeObserver(scheduleDraw);
    resizing.observe(chart);
    resizing.observe(lossChart);
}

/**
 * Show the transform chosen for the chart, fetched from the server,
 * keeping the marked subset, whose items are the same rows everywhere, and
 * the chosen axes when the features are unchanged
 */
async function showTransform() {
    const response = await fetch(
        `/node?name=${encodeURIComponent(chartOn.value)}`);
    if (!response.ok) return;
    const reply = await response.json();
    const {names, values} = numericFeatures(reply.features, reply.data);
    if (names.join("\u0000") !== features.join("\u0000")) {
        showFeatures(names);
    }
    data = values;
    redraw();
}

/**
 * Keep only the numeric features of a transform, since the charts draw
 * numbers and a text column would show nothing on their axes
 * @param {string[]} names The transform's feature names
 * @param {*[][]} values The transform as one array of values per feature
 * @returns {{names: string[], values: number[][]}} The numeric features
 */
export function numericFeatures(names, values) {
    const kept = names.map((_, i) => typeof values[i]?.[0] === "number");
    return {
        names: names.filter((_, i) => kept[i]),
        values: values.filter((_, i) => kept[i]),
    };
}

/**
 * Fill the axes' feature dropdowns for a newly loaded dataset, with the
 * first two features on the axes, and show the scatterplot
 * @param {string[]} features The dataset's feature names
 */
export function showFeatures(names) {
    features = names;
    // features named only by their column numbers, as generated datasets are,
    // shown as "Feature 0" and so on so a bare number reads as a feature
    const numbered = names.every((name, i) => name === String(i));
    for (const select of [xFeature, yFeature]) {
        select.replaceChildren(...names.map((name, index) =>
            new Option(numbered ? `Feature ${name}` : name, index)));
    }
    xFeature.value = 0;
    yFeature.value = Math.min(1, names.length - 1);
    for (const select of [xFeature, yFeature]) {
        select.dispatchEvent(new Event("input")); // refit it
    }
    plot.hidden = false;
}

/**
 * Show a newly loaded dataset on the scatterplot, with no subset selected
 * @param {number[][]} values The dataset as one array of values per feature
 */
export function showData(values) {
    data = values;
    subset = new Set();
    chartSet.value = "both";
    chartSetField.hidden = true;
    redraw();
}

/**
 * Mark the best subset found so far on the scatterplot
 * @param {Set<number>} indices The indices of the items in the subset
 */
export function showSubset(indices) {
    subset = indices;
    if (indices.size) chartSetField.hidden = false;
    scheduleDraw();
}

/**
 * Keep the solving loss's terms, for the charts' error markers of the
 * terms that read the shown transform, and offer the Markers switch
 * @param {Object[]} objectives The terms with their names and settings
 */
export function showTerms(objectives) {
    terms = objectives ?? [];
    chartMarkersField.hidden = terms.length === 0;
    scheduleDraw();
}

/**
 * The subset as the Set control shows it: none while the chart shows
 * the dataset alone, so the markers rest like before a selection
 */
function shownSubset() {
    return chartSet.value === "dataset" ? new Set() : subset;
}

/**
 * The Set control's style: the unmarked items vanish while the chart
 * shows the subset alone, keeping the dataset's axis extents
 */
function shownStyle() {
    return chartSet.value === "subset" ? {fade: 0} : {};
}

/**
 * The Preserve terms reading the shown transform, while the markers are
 * on and a subset is marked
 */
function preserving() {
    if (chartMarkers.value !== "on" || !shownSubset().size) return [];
    return terms.filter(term => term.name === "Preserve"
        && (term.settings.on ?? "data") === chartOn.value);
}

/**
 * The bins behind a coverage term, when the chart shows the view its
 * discretize step read: the step's uniform bin count, or null
 * @param {Object} term The DiscreteCoverage term
 * @returns {number|null} The number of bins over each shown feature
 */
function coverageBins(term) {
    let name = term.settings.on ?? "data";
    for (let node = treeNode(name); node; node = treeNode(node.parent)) {
        if (node.transform !== "discretize") continue;
        if (node.settings.strategy && node.settings.strategy !== "uniform") {
            return null; // other strategies' edges are not recomputable
        }
        return node.parent === chartOn.value
            ? node.settings.bins ?? 5 : null;
    }
    return null;
}

/**
 * The covered and uncovered bin markers of the coverage terms: one at
 * each bin's centre on each axis, filled when the subset reaches it
 * @returns {Object[]} The marker points for the chart
 */
function covering() {
    const shown = shownSubset();
    if (chartMarkers.value !== "on" || !shown.size) return [];
    const points = [];
    const rows = [...shown];
    for (const term of terms) {
        if (term.name !== "DiscreteCoverage") continue;
        const bins = coverageBins(term);
        if (!bins) continue;
        for (const [feature, values] of data.entries()) {
            const low = d3.min(values);
            const width = (d3.max(values) - low) / bins;
            const reached = new Set(rows.map(row => Math.min(
                Math.floor((values[row] - low) / width), bins - 1)));
            for (let bin = 0; bin < bins; bin++) {
                points.push(reached.has(bin)
                    ? {feature, value: low + (bin + 0.5) * width,
                       filled: true, r: 2, color: "currentColor"}
                    : {feature, value: low + (bin + 0.5) * width,
                       filled: false});
            }
        }
    }
    return points;
}

/**
 * A metric of one shown feature over the dataset and over the subset
 * @param {string} metric The metric's name
 * @param {number} feature The index of the feature in the shown data
 * @returns {number[][]} [dataset, subset] value pairs, one per bar
 */
function measured(metric, feature) {
    const all = data[feature];
    const picked = [...subset].map(item => all[item]);
    if (metric === "mean") {
        return [[d3.mean(all), d3.mean(picked)]];
    }
    if (metric === "range") { // both ends of the span
        return [[d3.min(all), d3.min(picked)],
                [d3.max(all), d3.max(picked)]];
    }
    return [];
}

/**
 * Start a fresh loss chart for a selection that has just started, with the
 * subset size charted beside it when the selection leaves the size variable
 * @param {boolean} variable Whether the subset size is variable
 */
export function startLoss(variable) {
    improvements = [];
    evaluations = 1;
    elapsed = 0;
    sized = variable;
    sizeChart.hidden = !sized;
    if (!sized) sizeChart.replaceChildren();
    drawLossChart();
}

/**
 * The scatterplot's mark radius as a fraction of its plot, which the
 * exact-extent axes make the radius on a transform scaled to [0, 1]
 */
export function markFraction() {
    const margin = plots.defaults.margin;
    const side = Math.max(1, chart.clientWidth - margin.left - margin.right);
    return Number((plots.defaults.radius / side).toPrecision(1));
}

/**
 * Show the best loss found so far over the evaluations on the loss chart
 * @param {number[][]} best The [evaluation, time, loss, size] of each new
 *     best subset
 * @param {number} count The number of evaluations so far
 * @param {number} time The seconds the selection has run so far
 */
export function showLoss(best, count, time) {
    improvements = best;
    evaluations = count;
    elapsed = time;
    scheduleDraw();
}

/**
 * Redraw the charts at the next animation frame, so that a burst of
 * improvements is drawn once rather than once per message
 */
export function scheduleDraw() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(() => {
        drawPending = false;
        if (data) redraw();
        // only once a selection has started drawing it
        if (lossChart.hasChildNodes()) drawLossChart();
    });
}

/**
 * Redraw the chart chosen in the chart dropdown: the scatterplot with the
 * features chosen on its axes, or the parallel coordinates of every feature
 */
export function redraw() {
    const parallel = chartType.value === "Parallel coordinates";
    xAxisField.hidden = parallel; // every feature is on the chart already
    yAxisField.hidden = parallel;
    plot.classList.toggle("wide", parallel); // half as tall, twice as wide
    if (parallel) {
        drawParallelCoordinates(data, shownSubset());
        return;
    }
    const x = Number(xFeature.value);
    const y = Number(yFeature.value);
    drawScatterplot(data, x, y, shownSubset());
}

/**
 * Remove the loss chart, until a selection starts drawing it again
 */
export function clearLossChart() {
    improvements = [];
    evaluations = 1;
    elapsed = 0;
    lossChart.replaceChildren();
    sizeChart.replaceChildren();
    sizeChart.hidden = true;
    lossXAxisField.hidden = true;
}

/**
 * Draw a square scatterplot of two features of the dataset filling the width
 * of the chart div
 * @param {number[][]} data The dataset as one array of values per feature
 * @param {number} xIndex The index of the feature on the x axis
 * @param {number} yIndex The index of the feature on the y axis
 * @param {Set<number>} subset The indices of the selected items to mark
 */
function drawScatterplot(data, xIndex, yIndex, subset) {
    const width = chart.clientWidth;
    const margin = plots.defaults.margin;

    // the feature dropdowns centred along their axes, as axis names
    xAxisField.style.left = `${(margin.left + width - margin.right) / 2}px`;
    yAxisField.style.top = `${(margin.top + width - margin.bottom) / 2}px`;

    chart.replaceChildren(plots.scatterplot(data[xIndex], data[yIndex],
        {...styling, ...shownStyle(), width, marked: subset,
         pad: 1.5 * markFraction()})); // the points lift off the axes
         // by a touch more than their own radius
}

/**
 * Draw a parallel coordinates chart of every feature of the dataset filling
 * the width of the chart div
 * @param {number[][]} data The dataset as one array of values per feature
 * @param {Set<number>} subset The indices of the selected items to mark
 */
function drawParallelCoordinates(data, subset) {
    const width = chart.clientWidth;

    // features named only by their column numbers read as feature names,
    // matching the scatterplot's axis dropdowns
    const numbered = features.every((name, i) => name === String(i));
    const names = numbered
        ? features.map(name => `Feature ${name}`) : features;

    // metric error bars on each axis, dataset value to subset value
    const bars = [];
    for (const term of preserving()) {
        for (const feature of data.keys()) {
            for (const [low, high] of
                    measured(term.settings.metric, feature)) {
                bars.push({feature, low, high});
            }
        }
    }

    const crossings = chartMarkers.value === "on" && subset.size > 0
        && terms.some(term => term.name === "Crossings"
            && (term.settings.on ?? "data") === chartOn.value);

    chart.replaceChildren(plots.parallelCoordinates(data,
        {...styling, ...shownStyle(), width, marked: subset, features: names,
         indicators: {bars, points: covering(), crossings}}));
}

/**
 * Draw a step chart of the best loss found so far over the evaluations,
 * and one of its subset size beside it when the size varies, together
 * four times as wide as tall, filling the width of the loss charts div
 */
function drawLossChart() {
    const width = lossChart.clientWidth;
    const height = Math.round(lossCharts.clientWidth * 0.25);

    // the x axis counts evaluations or seconds, as toggled on the axis;
    // whole evaluations, while seconds keep their decimals
    const timed = lossXAxis.value === "time";
    const along = timed ? point => point[1] : point => point[0];
    const span = timed ? elapsed : evaluations;

    // hold the latest best level out to the latest progress, for the loss
    // at index 2 of each improvement or the subset size at index 3
    const last = improvements.at(-1);
    const series = value => last
        ? [...improvements.map(point => [along(point), point[value]]),
           [span, last[value]]]
        : [];

    // the y axis name goes along the axis; the x axis name is the toggle,
    // centred below the axis like the scatterplot's feature dropdowns, or
    // below both charts when the subset size shares it
    const margin = plots.defaults.margin;
    lossXAxisField.style.left = sized
        ? `${lossCharts.clientWidth / 2}px`
        : `${(margin.left + width - margin.right) / 2}px`;
    lossXAxisField.hidden = false;

    const spec = {...styling, height, span, wholeTicks: !timed};
    lossChart.replaceChildren(plots.lossChart(series(2),
        {...spec, width, yLabel: "Loss"}));
    if (sized) sizeChart.replaceChildren(plots.lossChart(series(3),
        {...spec, width: sizeChart.clientWidth, wholeValues: true,
         lineColor: "var(--dark-green)", yLabel: "Subset Size"}));
}
