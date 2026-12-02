// Shared d3 chart drawing for the web application and the package's figure
// pipeline: pure functions from data and a spec to an SVG element. Styling
// rides along as inline styles, so the charts do not depend on any page
// stylesheet; the colors default to the palette's variables, defined by
// whichever page shows the chart loading palette.css

const plots = {
    // the spec every chart starts from; a call's own spec overrides it
    defaults: {
        margin: {top: 20, right: 20, bottom: 60, left: 75},
        font: "inherit", // of the tick values
        tickSize: "inherit",
        labelFont: "inherit", // of the axis names
        labelSize: "inherit",
        color: "var(--green)",
        markedColor: "var(--dark-green)",
        errorColor: "var(--orange)", // of the error bars and markers
        fade: 0.4, // the opacity of the unmarked items
        radius: 4,
        lineColor: "var(--orange)",
        lineWidth: 2,
        itemWidth: 1, // of each item's line across the parallel axes
        markedWidth: 2, // of the marked items' lines
        shared: true, // one scale across the parallel axes, or one each
    },

    /**
     * Draw a scatterplot of two features, square unless the spec sets a
     * height, with the marked items drawn solid over the faded rest
     * @param {number[]} xValues The values on the x axis, one per item
     * @param {number[]} yValues The values on the y axis, one per item
     * @param {object} spec The width, and any defaults overridden, with
     *     the indices of the items to mark as marked
     * @returns {SVGElement} The drawn scatterplot
     */
    scatterplot(xValues, yValues, spec = {}) {
        spec = {...this.defaults, ...spec};
        const {width, margin} = spec;
        const height = spec.height ?? width;
        const marked = new Set(spec.marked ?? []);

        // exact extents, so the plot is each feature stretched over a
        // unit square: a mark's radius is the same fraction of the plot
        // as of a transform scaled to [0, 1]; pad lifts the points off
        // the axes by that share of each span instead
        const padded = values => {
            const [low, high] = d3.extent(values);
            const give = (spec.pad ?? 0) * (high - low);
            return [low - give, high + give];
        };
        const x = d3.scaleLinear()
            .domain(spec.xDomain ?? padded(xValues))
            .range([margin.left, width - margin.right]);
        const y = d3.scaleLinear()
            .domain(spec.yDomain ?? padded(yValues))
            .range([height - margin.bottom, margin.top]);

        const svg = d3.create("svg")
            .attr("width", width)
            .attr("height", height);
        // inline styles on the axes, over the attributes d3 sets there
        const ticks = group => {
            group.style("font-family", spec.font)
                .style("font-size", spec.tickSize);
            group.selectAll("path.domain, line") // hairlines in print
                .style("stroke-width", spec.axisWidth ?? 1);
        };

        const xAxis = d3.axisBottom(x);
        const yAxis = d3.axisLeft(y);
        if (spec.xFormat) xAxis.tickFormat(spec.xFormat);
        if (spec.yFormat) yAxis.tickFormat(spec.yFormat);
        if (spec.xTicks) xAxis.ticks(spec.xTicks);
        if (spec.yTicks) yAxis.ticks(spec.yTicks);
        if (spec.bare) { // the axis lines alone frame the plot
            xAxis.tickValues([]);
            yAxis.tickValues([]);
        }
        // explicit tick values override, sparse marks on small plots
        if (spec.xTickValues) xAxis.tickValues(spec.xTickValues);
        if (spec.yTickValues) yAxis.tickValues(spec.yTickValues);
        svg.append("g")
            .attr("transform", `translate(0,${height - margin.bottom})`)
            .call(xAxis).call(ticks);
        svg.append("g")
            .attr("transform", `translate(${margin.left},0)`)
            .call(yAxis).call(ticks);

        // with raster on, the unmarked items burn into one backing
        // image instead of thousands of svg circles, for render time
        // the draw order is shuffled, seeded for stable renders, so
        // overlaps blend the dataset instead of favoring its row order
        let items = d3.shuffler(d3.randomLcg(0.9))(
            d3.range(xValues.length));
        if (spec.raster) {
            const ratio = spec.rasterRatio ?? 2; // image sharpness
            const canvas = document.createElement("canvas");
            canvas.width = Math.round(width * ratio);
            canvas.height = Math.round(height * ratio);
            const brush = canvas.getContext("2d");
            brush.scale(ratio, ratio);
            const resolved = {}; // canvas needs the palette variables'
            const resolve = color => { // computed colors, each once
                if (!(color in resolved)) {
                    const probe = document.createElement("span");
                    probe.style.color = color;
                    document.body.append(probe);
                    resolved[color] = getComputedStyle(probe).color;
                    probe.remove();
                }
                return resolved[color];
            };
            brush.globalAlpha = spec.fade;
            for (const item of items) {
                if (marked.has(item)) continue;
                brush.fillStyle = resolve(
                    spec.colors ? spec.colors[item] : spec.color);
                brush.beginPath();
                brush.arc(x(xValues[item]), y(yValues[item]),
                          spec.radius, 0, 2 * Math.PI);
                brush.fill();
            }
            svg.append("image")
                .attr("href", canvas.toDataURL("image/png"))
                .attr("width", width).attr("height", height)
                .attr("preserveAspectRatio", "none");
            items = items.filter(item => marked.has(item));
        }

        // indicators draw under the marked items, which stay on top
        const indicators = spec.indicators ?? {};
        const drawn = svg.append("g");

        svg.append("g")
            .selectAll("circle")
            .data(items)
            .join("circle")
            .attr("cx", i => x(xValues[i]))
            .attr("cy", i => y(yValues[i]))
            .attr("r", spec.radius)
            .classed("selected", i => marked.has(i))
            .style("fill", i => marked.has(i) ? spec.markedColor
                : spec.colors ? spec.colors[i] : spec.color)
            .style("opacity", i => marked.has(i) ? 1 : spec.fade)
            .filter(i => marked.has(i))
            .raise(); // draw the marked items over the rest

        // error indicators in data coordinates: segments between a
        // dataset value and the subset's, and markers at single values,
        // hollow for the dataset's and filled for the subset's
        for (const [x1, y1, x2, y2] of indicators.segments ?? []) {
            drawn.append("line")
                .attr("x1", x(x1)).attr("y1", y(y1))
                .attr("x2", x(x2)).attr("y2", y(y2))
                .style("stroke", spec.errorColor)
                .style("stroke-width", 3);
        }
        for (const point of indicators.points ?? []) {
            const color = point.color ?? spec.errorColor;
            drawn.append("circle")
                .attr("cx", x(point.x)).attr("cy", y(point.y))
                .attr("r", point.r ?? (point.filled ? 4 : 5))
                .style("stroke", color)
                .style("stroke-width", 1.5)
                .style("fill", point.filled ? color : "none");
        }

        return svg.node();
    },

    /**
     * Draw the filled density contours of 2D points: the kernel
     * density estimate banded into levels of the color, lightest band
     * outermost, framed by bare axis lines
     * @param {number[]} xValues The values on the x axis, one per item
     * @param {number[]} yValues The values on the y axis, one per item
     * @param {object} spec The width, and any defaults overridden, with
     *     xDomain and yDomain fixing the axes, bandwidth the kernel's
     *     spread in pixels, and levels the number of bands
     * @returns {SVGElement} The drawn density
     */
    densityContours(xValues, yValues, spec = {}) {
        spec = {...this.defaults, ...spec};
        const {width, margin} = spec;
        const height = spec.height ?? width;
        const x = d3.scaleLinear()
            .domain(spec.xDomain ?? d3.extent(xValues))
            .range([margin.left, width - margin.right]);
        const y = d3.scaleLinear()
            .domain(spec.yDomain ?? d3.extent(yValues))
            .range([height - margin.bottom, margin.top]);

        const svg = d3.create("svg")
            .attr("width", width)
            .attr("height", height);

        const levels = spec.levels ?? 5;
        const contours = d3.contourDensity()
            .x(item => x(xValues[item]))
            .y(item => y(yValues[item]))
            .size([width, height])
            .bandwidth(spec.bandwidth ?? 10)
            .thresholds(levels)
            (d3.range(xValues.length));
        const path = d3.geoPath();
        for (const [level, contour] of contours.entries()) {
            svg.append("path")
                .attr("d", path(contour))
                .style("fill", spec.color)
                .style("fill-opacity",
                       (level + 1) / (contours.length + 1))
                .style("stroke", "none");
        }

        return svg.node(); // no axes: the page frames the cells
    },

    /**
     * Draw a parallel coordinates chart of every feature on an axis, on one
     * shared scale written on the leftmost axis, or on its own scale when
     * shared is off; half as tall as wide unless the spec sets a height,
     * with the lines of the marked items drawn solid over the faded rest
     * @param {number[][]} data The dataset as one array of values per feature
     * @param {object} spec The width, and any defaults overridden, with
     *     features for the axis names and the indices of the items to mark
     *     as marked
     * @returns {SVGElement} The drawn chart
     */
    parallelCoordinates(data, spec = {}) {
        spec = {...this.defaults,
                margin: {...this.defaults.margin, left: 35}, ...spec};
        const {width} = spec;
        const height = spec.height ?? Math.round(width * 0.5);
        const marked = new Set(spec.marked ?? []);
        const names = spec.features ?? data.map((_, i) => String(i));
        const longest = Math.max(...names.map(name => name.length));
        const margin = {...spec.margin, bottom: spec.bare
            ? spec.margin.bottom // no labels claim room below bare axes
            : Math.max(spec.margin.bottom, longest * 10 + 16)};

        const x = d3.scalePoint()
            .domain(d3.range(data.length))
            .range([margin.left, width - margin.right]);
        const yTicks = Math.max(2, Math.floor(
            (height - margin.top - margin.bottom) / 40));
        const range = [height - margin.bottom, margin.top];
        // bare axes show no tick values, so their domains stay exact
        // extents instead of rounding out to nice ticks, filling the room
        const rounded = scale => spec.bare ? scale : scale.nice(yTicks);
        let ys;
        if (spec.shared) {
            const y = rounded(d3.scaleLinear()
                .domain(d3.extent(data.flat())))
                .range(range);
            ys = data.map(() => y);
        } else {
            ys = data.map(values => rounded(d3.scaleLinear()
                .domain(d3.extent(values)))
                .range(range));
        }

        const svg = d3.create("svg")
            .attr("width", width)
            .attr("height", height);
        const ticks = group => group.style("font-family", spec.font)
            .style("font-size", spec.tickSize);

        // with raster on, the unmarked items burn into one backing
        // image instead of thousands of svg paths, for render time
        let items = d3.range(data[0].length);
        if (spec.raster) {
            const ratio = spec.rasterRatio ?? 2; // image sharpness
            const canvas = document.createElement("canvas");
            canvas.width = Math.round(width * ratio);
            canvas.height = Math.round(height * ratio);
            const brush = canvas.getContext("2d");
            brush.scale(ratio, ratio);
            const probe = document.createElement("span"); // canvas needs
            probe.style.color = spec.color; // the palette variable's
            document.body.append(probe); // computed color
            brush.strokeStyle = getComputedStyle(probe).color;
            probe.remove();
            brush.globalAlpha = spec.fade;
            brush.lineWidth = spec.itemWidth;
            for (const item of items) {
                if (marked.has(item)) continue;
                brush.beginPath();
                data.forEach((values, feature) => brush[
                    feature ? "lineTo" : "moveTo"](
                    x(feature), ys[feature](values[item])));
                brush.stroke();
            }
            svg.append("image")
                .attr("href", canvas.toDataURL("image/png"))
                .attr("width", width).attr("height", height)
                .attr("preserveAspectRatio", "none");
            items = items.filter(item => marked.has(item));
        }

        // one line per item through its value on each feature's axis
        const line = item => d3.line()
            .x(feature => x(feature))
            .y(feature => ys[feature](data[feature][item]))
            (d3.range(data.length));
        svg.append("g")
            .selectAll("path")
            .data(items)
            .join("path")
            .attr("d", line)
            .classed("selected", item => marked.has(item))
            .style("fill", "none")
            .style("stroke", item =>
                marked.has(item) ? spec.markedColor : spec.color)
            .style("stroke-width", item =>
                marked.has(item) ? spec.markedWidth : spec.itemWidth)
            .style("opacity", item => marked.has(item) ? 1 : spec.fade)
            .filter(item => marked.has(item))
            .raise(); // draw the marked items over the rest

        for (const [feature, y] of ys.entries()) {
            const axis = spec.shared && feature > 0
                ? d3.axisLeft(y).ticks(yTicks).tickFormat(() => "")
                : d3.axisLeft(y).ticks(yTicks);
            if (spec.bare) axis.tickValues([]) // the axis lines alone,
                .tickSizeOuter(0); // without the domain's end caps
            svg.append("g")
                .attr("transform", `translate(${x(feature)},0)`)
                .call(axis).call(ticks);
            if (spec.bare) continue; // and no feature names either
            svg.append("text")
                .attr("class", "axisLabel")
                .attr("transform", `translate(${x(feature)},` +
                    `${height - margin.bottom + 10}) rotate(-90)`)
                .attr("text-anchor", "end")
                .attr("dominant-baseline", "middle")
                .style("font-family", spec.labelFont)
                .style("font-size", spec.labelSize)
                .style("fill", "currentColor")
                .text(names[feature]);
        }

        // error indicators on the feature axes: capped bars between a
        // dataset value and the subset's, and markers at single values,
        // hollow for the dataset's and filled for the subset's
        const indicators = spec.indicators ?? {};
        const drawn = svg.append("g");
        for (const bar of indicators.bars ?? []) {
            const at = x(bar.feature);
            const ends = [ys[bar.feature](bar.low),
                          ys[bar.feature](bar.high)];
            drawn.append("line")
                .attr("x1", at).attr("y1", ends[0])
                .attr("x2", at).attr("y2", ends[1])
                .style("stroke", spec.errorColor)
                .style("stroke-width", 3);
            for (const end of ends) { // the caps of the bar
                drawn.append("line")
                    .attr("x1", at - 7).attr("y1", end)
                    .attr("x2", at + 7).attr("y2", end)
                    .style("stroke", spec.errorColor)
                    .style("stroke-width", 2);
            }
        }
        for (const point of indicators.points ?? []) {
            const color = point.color ?? spec.errorColor;
            drawn.append("circle")
                .attr("cx", x(point.feature))
                .attr("cy", ys[point.feature](point.value))
                .attr("r", point.r ?? (point.filled ? 4 : 5))
                .style("stroke", color)
                .style("stroke-width", 1.5)
                .style("fill", point.filled ? color : "none");
        }

        // a dot where each pair of marked lines crosses between axes
        if (indicators.crossings) {
            const items = [...marked];
            for (let feature = 0; feature + 1 < data.length; feature++) {
                const sides = [x(feature), x(feature + 1)];
                const at = item => [ys[feature](data[feature][item]),
                    ys[feature + 1](data[feature + 1][item])];
                for (const [i, a] of items.entries()) {
                    const [a0, a1] = at(a);
                    for (const b of items.slice(i + 1)) {
                        const [b0, b1] = at(b);
                        if ((a0 - b0) * (a1 - b1) >= 0) continue;
                        const t = (a0 - b0) / ((a0 - b0) - (a1 - b1));
                        drawn.append("circle")
                            .attr("cx", sides[0] + t * (sides[1] - sides[0]))
                            .attr("cy", a0 + t * (a1 - a0))
                            .attr("r", 2.5)
                            .style("fill", spec.errorColor);
                    }
                }
            }
        }

        return svg.node();
    },

    /**
     * Draw a step chart of a quantity holding its level between points,
     * such as the best loss found so far, a quarter as tall as wide
     * unless the spec sets a height
     * @param {number[][]} points The [along, value] points of the line
     * @param {object} spec The width, and any defaults overridden, with
     *     span for the x axis's reach, wholeTicks for only whole ticks
     *     written short with SI prefixes such as 10k, wholeValues for
     *     only whole ticks up the y axis, and yLabel for a name along it
     * @returns {SVGElement} The drawn chart
     */
    lossChart(points, spec = {}) {
        spec = {...this.defaults, ...spec};
        const {width, margin} = spec;
        const scale = spec.scale ?? 1; // inflates the fixed offsets of
        // a chart designed to print scaled down, like trendChart's
        const height = spec.height ?? Math.round(width * 0.25);
        const span = spec.span ?? points.at(-1)?.[0] ?? 1;

        // about one tick per 80 pixels across and 40 pixels up, on axes
        // rounded out to a whole tick so there is always one at each end
        const xTicks = Math.max(2, Math.floor(
            (width - margin.left - margin.right) / 80));
        const x = d3.scaleLinear()
            .domain([0, span > 0 ? span : 1])
            .range([margin.left, width - margin.right])
            .nice(xTicks);
        const yTicks = Math.max(3, Math.floor(
            (height - margin.top - margin.bottom) / 22));
        const y = d3.scaleLinear()
            .domain(points.length ? d3.extent(points, p => p[1]) : [0, 1])
            .range([height - margin.bottom, margin.top])
            .nice(yTicks);

        const svg = d3.create("svg")
            .attr("width", width)
            .attr("height", height);
        const ticks = group => group.style("font-family", spec.font)
            .style("font-size", spec.tickSize);

        const xAxis = d3.axisBottom(x)
            .tickSize(6 * scale).tickPadding(3 * scale);
        if (spec.wholeTicks) xAxis
            .tickValues(x.ticks(xTicks).filter(Number.isInteger))
            .tickFormat(d3.format("~s"));
        else xAxis.ticks(xTicks);
        svg.append("g")
            .attr("transform", `translate(0,${height - margin.bottom})`)
            .call(xAxis).call(ticks);
        const yAxis = d3.axisLeft(y)
            .tickSize(6 * scale).tickPadding(3 * scale);
        if (spec.wholeValues) yAxis
            .tickValues(y.ticks(yTicks).filter(Number.isInteger))
            .tickFormat(d3.format("d"));
        else yAxis.ticks(yTicks);
        const yGroup = svg.append("g")
            .attr("transform", `translate(${margin.left},0)`)
            .call(yAxis).call(ticks);
        if (spec.yLog && !spec.yBare) scientific(yGroup);

        if (spec.yLabel) {
            const middle = (margin.top + height - margin.bottom) / 2;
            svg.append("text")
                .attr("class", "axisLabel")
                .attr("transform", `translate(16,${middle}) rotate(-90)`)
                .attr("dominant-baseline", "middle")
                .attr("text-anchor", "middle")
                .style("font-family", spec.labelFont)
                .style("font-size", spec.labelSize)
                .style("fill", "currentColor")
                .text(spec.yLabel);
        }

        // a reference level, drawn once the chart's range reaches it
        const [low, high] = y.domain();
        if (spec.reference != null
                && spec.reference >= low && spec.reference <= high) {
            svg.append("line")
                .attr("x1", margin.left)
                .attr("x2", width - margin.right)
                .attr("y1", y(spec.reference))
                .attr("y2", y(spec.reference))
                .style("stroke", "currentColor")
                .style("stroke-opacity", 0.2);
        }

        const line = d3.line()
            .x(point => x(point[0]))
            .y(point => y(point[1]))
            .curve(d3.curveStepAfter);
        svg.append("path")
            .attr("class", "best")
            .attr("d", line(points))
            .style("fill", "none")
            .style("stroke", spec.lineColor)
            .style("stroke-width", spec.lineWidth);

        return svg.node();
    },

    /**
     * Draw an experiment's trend: every trial as a faint point, the mean
     * of each series as a line, and a band of one standard deviation
     * @param {Object[]} series One per line, each with a name, a color,
     *     and values as [x, y] points, several trials per x
     * @param {object} spec The width, and any defaults overridden, with
     *     xLog and yLog for logarithmic axes, and title, xLabel, yLabel
     * @returns {SVGElement} The drawn chart
     */
    trendChart(series, spec = {}) {
        spec = {...this.defaults, ...spec};
        const {width, margin} = spec;
        const scale = spec.scale ?? 1; // inflates the fixed offsets of
        // a chart designed to print scaled down, like the combined one
        const height = spec.height ?? Math.round(width * 0.8);

        // the mean and deviation of each series at each condition,
        // computed geometrically on a log axis where the linear ones
        // would ride outliers and plunge below the data
        const lines = series.map(line => ({...line,
            stats: d3.groups(line.values, value => value[0])
                .sort((a, b) => a[0] - b[0])
                .map(([at, pairs]) => {
                    let values = pairs.map(pair => pair[1]);
                    if (spec.yLog) values = values.map(Math.log10);
                    const mean = d3.mean(values);
                    const deviation = d3.deviation(values) ?? 0;
                    const back = spec.yLog
                        ? value => 10 ** value : value => value;
                    return {at, mean: back(mean),
                            low: back(mean - deviation),
                            high: back(mean + deviation)};
                })}));

        const xValues = series.flatMap(line =>
            line.values.map(value => value[0]));
        const yValues = series.flatMap(line =>
            line.values.map(value => value[1]))
            .concat(lines.flatMap(line =>
                line.stats.flatMap(stat => [stat.low, stat.high])));
        const positives = yValues.filter(value => value > 0);
        const yDomain = spec.yDomain ?? (spec.yLog
            ? [d3.min(positives), d3.max(positives)]
            : d3.extent(yValues));
        // data lifts off the axes: log scales pad a slice of a decade,
        // linear scales a few percent, and a linear x starts at zero
        const give = spec.padLog ?? 1.25;
        const share = spec.padLinear ?? 0.04;
        const padded = ([low, high], log) => log
            ? [low / give, high * give]
            : [low - (high - low) * share, high + (high - low) * share];
        const [xLow, xHigh] = d3.extent(xValues);
        const x = (spec.xLog ? d3.scaleLog() : d3.scaleLinear())
            .domain(spec.xLog // a tight x ends exactly at the top
                ? [xLow / give, spec.xTight ? xHigh : xHigh * give]
                : [Math.min(0, xLow),
                   spec.xTight ? xHigh : xHigh * (1 + share / 2)])
            .range([margin.left, width - margin.right]);
        const yPadded = padded(yDomain, spec.yLog);
        // a tight top ends the axis exactly at the domain's top, so a
        // forced landmark like the normalized 1 is the last mark
        if (spec.yTight) yPadded[1] = yDomain[1];
        const y = (spec.yLog ? d3.scaleLog() : d3.scaleLinear())
            .domain(yPadded)
            .range([height - margin.bottom, margin.top]);
        const under = y.domain()[0]; // bands clamp at the chart's floor

        const svg = d3.create("svg")
            .attr("width", width)
            .attr("height", height);
        const ticks = group => {
            group.style("font-family", spec.font)
                .style("font-size", spec.tickSize);
            group.selectAll("path.domain, line") // hairlines in print
                .style("stroke-width", spec.axisWidth ?? 1);
        };
        // a logarithmic axis ticks at the powers of ten in its span
        const powers = scale => d3.range(
            Math.ceil(Math.log10(scale.domain()[0]) - 1e-9),
            Math.floor(Math.log10(scale.domain()[1]) + 1e-9) + 1)
            .map(power => 10 ** power);
        const xAxis = d3.axisBottom(x)
            .tickSize(6 * scale).tickPadding(3 * scale);
        if (spec.xLog) xAxis.tickValues((spec.xTicks ?? powers(x))
                .filter(tick => tick >= x.domain()[0]
                             && tick <= x.domain()[1]))
            .tickFormat(d3.format("~g"));
        else xAxis.ticks(Math.max(2,
            (width - margin.left - margin.right) / (80 * scale)));
        if (spec.xBare) xAxis.tickFormat(() => ""); // labelled below instead
        // logarithmic ticks read as powers of ten, as in the paper
        const scientific = group => group.selectAll(".tick text")
            .each(function(value) {
                const label = d3.select(this);
                if (!label.text()) return; // bare axes stay unlabelled
                label.text(null);
                label.append("tspan").text("10");
                label.append("tspan")
                    .attr("dy", "-0.5em")
                    .style("font-size", "75%")
                    .text(Math.round(Math.log10(value)));
            });
        // every piece carries its role, and the data its series colour,
        // so a page can reveal the chart a piece at a time
        const xGroup = svg.append("g")
            .attr("data-role", "xAxis")
            .attr("transform", `translate(0,${height - margin.bottom})`)
            .call(xAxis).call(ticks);
        if (spec.xLog && !spec.xBare) scientific(xGroup);
        const yAxis = d3.axisLeft(y)
            .tickSize(6 * scale).tickPadding(3 * scale);
        if (spec.yLog) yAxis.tickValues(powers(y)).tickFormat(d3.format("~g"));
        else yAxis.ticks(Math.max(2, // the same ticks whether labelled
            (height - margin.top - margin.bottom) / (35 * scale)));
        if (spec.yBare) yAxis.tickFormat(() => ""); // shares the row's left
        const yGroup = svg.append("g")
            .attr("data-role", "yAxis")
            .attr("transform", `translate(${margin.left},0)`)
            .call(yAxis).call(ticks);
        if (spec.yLog && !spec.yBare) scientific(yGroup);

        let title = null;
        let yTitle = null;
        const titleX = spec.titleAt // a title may center elsewhere,
            ?? (margin.left + width - margin.right) / 2; // like a pair
        // with a yCircle, the y label becomes a row title: the bold
        // title size, with the circled letter sharing its rotated line
        const rowTitle = label =>
            label === spec.yLabel && spec.yCircle;
        for (const [label, symbol, place, weight] of [
            [spec.title, null, `translate(${titleX},${12 * scale})`,
             "bold"],
            [spec.xLabel, spec.xSymbol, `translate(${(margin.left + width
                - margin.right) / 2},${height - 5 * scale})`, null],
            [spec.yLabel, spec.ySymbol, `translate(${9 * scale},${(
                margin.top + height
                - margin.bottom) / 2}) rotate(-90)`, null],
        ]) {
            if (!label) continue;
            const text = svg.append("text")
                .attr("class", "axisLabel")
                .attr("data-role", label === spec.title ? "title"
                    : label === spec.xLabel ? "xLabel" : "rowTitle")
                .attr("transform", place)
                .attr("text-anchor", "middle")
                .attr("dominant-baseline", // the row titles centre on
                    rowTitle(label) ? "central" : "middle") // the line
                .style("font-family", spec.labelFont)
                .style("font-size", label === spec.title || rowTitle(label)
                    ? spec.titleSize ?? spec.labelSize : spec.labelSize)
                .style("font-weight", rowTitle(label) ? "bold" : weight)
                .style("fill", "currentColor")
                .text(symbol ? `${label} (` : label);
            if (symbol) { // the swept variable, in italic as in the paper
                text.append("tspan")
                    .style("font-style", "italic")
                    .text(symbol);
                text.append("tspan").text(")");
            }
            if (!symbol && label.includes("\n")) { // a wrapped title:
                text.text(null); // one centred tspan per line
                label.split("\n").forEach((line, row) => text
                    .append("tspan").attr("x", 0)
                    .attr("dy", row ? "1.05em" : 0).text(line));
            }
            if (label === spec.title) title = text;
            if (rowTitle(label)) yTitle = text;
        }

        if (yTitle) { // the circled letter before the y row title
            const radius = spec.circleRadius ?? 8;
            yTitle.attr("x", radius + 2.5 * scale); // the circle
            // extends the line, so the label shifts to stay centred
            document.body.append(svg.node()); // to measure
            const half = yTitle.node().getComputedTextLength() / 2;
            svg.node().remove();
            const turned = svg.append("g").attr("data-role", "rowTitle")
                .attr("transform",
                `translate(${9 * scale},${(margin.top + height
                    - margin.bottom) / 2}) rotate(-90)`);
            const before = -half - 2.5 * scale;
            turned.append("circle")
                .attr("cx", before).attr("cy", 0).attr("r", radius)
                .style("fill", "none")
                .style("stroke", "currentColor")
                .style("stroke-width", 0.53 * scale); // the paper's 0.4pt
            turned.append("text")
                .attr("x", before)
                .attr("text-anchor", "middle")
                .attr("dominant-baseline", "central")
                .style("font-family", spec.circleFont
                    ?? "'Paper Sans', Helvetica, sans-serif")
                .style("font-size", `${(radius * 1.52).toFixed(1)}px`)
                .style("fill", "currentColor")
                .text(spec.yCircle);
        }

        if (spec.circle && title) { // a circled number beside the title
            const radius = spec.circleRadius ?? 8;
            document.body.append(svg.node()); // attach to measure the
            const first = title.select("tspan").empty() // title's
                ? title.node() // first line, the wrapped rest hang
                : title.select("tspan").node(); // below it
            const half = first.getComputedTextLength() / 2;
            svg.node().remove();
            const at = [titleX - half - radius - 6 * scale,
                        12 * scale];
            svg.append("circle").attr("data-role", "title")
                .attr("cx", at[0]).attr("cy", at[1]).attr("r", radius)
                .style("fill", "none")
                .style("stroke", "currentColor")
                .style("stroke-width", 0.53 * scale); // the paper's 0.4pt
            svg.append("text").attr("data-role", "title")
                .attr("x", at[0]).attr("y", at[1] + 0.5 * scale)
                .attr("text-anchor", "middle")
                .attr("dominant-baseline", "middle")
                .style("font-family", spec.circleFont
                    ?? "'Paper Sans', Helvetica, sans-serif")
                .style("font-size", `${(radius * 1.52).toFixed(1)}px`) // 7pt digits
                .style("fill", "currentColor")
                .text(spec.circle);
        }

        if (spec.legend) { // one flat line of entries from legendAt,
            // free to run past the chart since edges stay visible
            const at = spec.legendAt ?? [margin.left + 8, margin.top + 10];
            const gap = spec.legendSpacing ?? 12 * scale;
            let across = at[0];
            document.body.append(svg.node()); // attach to measure labels
            for (const entry of spec.legend) {
                const item = svg.append("g").attr("data-role", "legend")
                    .attr("data-color", entry.color);
                item.append("line")
                    .attr("x1", across).attr("x2", across + 12 * scale)
                    .attr("y1", at[1]).attr("y2", at[1])
                    .style("stroke", entry.color)
                    .style("stroke-width", 2 * scale);
                const text = item.append("text")
                    .attr("x", across + 15 * scale)
                    .attr("y", at[1])
                    .attr("dominant-baseline", "middle")
                    .style("font-family", spec.labelFont)
                    .style("font-size", spec.legendSize ?? spec.tickSize)
                    .style("fill", "currentColor")
                    .text(entry.name);
                across += 15 * scale
                    + text.node().getComputedTextLength() + gap;
            }
            svg.node().remove();
        }

        if (spec.legendStacked) { // a single stacked legend inside
            // the plot's top left corner: each entry carries the
            // series' whole encoding, the deviation box, the mean
            // line, and a centered trial dot
            const at = spec.legendStackedAt ?? [margin.left + 5 * scale,
                                               margin.top + 8 * scale];
            const gap = spec.legendStackedSpacing ?? 9 * scale;
            const box = [16 * scale, 7 * scale]; // each swatch
            spec.legendStacked.forEach(({name, color}, row) => {
                const mid = at[1] + row * gap;
                const item = svg.append("g").attr("data-role", "legend")
                    .attr("data-color", color);
                item.append("rect")
                    .attr("x", at[0]).attr("y", mid - box[1] / 2)
                    .attr("width", box[0]).attr("height", box[1])
                    .style("fill", color).style("opacity", 0.15);
                item.append("line")
                    .attr("x1", at[0]).attr("x2", at[0] + box[0])
                    .attr("y1", mid).attr("y2", mid)
                    .style("stroke", color)
                    .style("stroke-width", spec.lineWidth)
                    .style("opacity", spec.lineOpacity ?? 0.85);
                item.append("circle")
                    .attr("cx", at[0] + box[0] / 2).attr("cy", mid)
                    .attr("r", spec.dotRadius ?? 2.5)
                    .style("fill", color)
                    .style("opacity", spec.dotOpacity ?? 0.25);
                item.append("text")
                    .attr("x", at[0] + box[0] + 4 * scale)
                    .attr("y", mid)
                    .attr("dominant-baseline", "middle")
                    .style("font-family", spec.labelFont)
                    .style("font-size", spec.legendSize ?? spec.tickSize)
                    .style("fill", "currentColor")
                    .text(name);
            });
        }

        for (const line of lines) {
            svg.append("path") // the deviation band behind everything
                .attr("data-role", "band").attr("data-color", line.color)
                .attr("d", d3.area()
                    .x(stat => x(stat.at))
                    .y0(stat => y(Math.max(stat.low, under)))
                    .y1(stat => y(stat.high))(line.stats))
                .style("fill", line.color)
                .style("opacity", spec.bandOpacity ?? 0.15);
        }
        // every trial dot, faintly: shuffled across the series with a
        // seeded order, so no series systematically covers another
        const dots = d3.shuffler(d3.randomLcg(0.9))(
            lines.flatMap(line => line.values.map(([at, value]) =>
                ({at, value, color: line.color}))));
        for (const {at, value, color} of dots) {
            svg.append("circle")
                .attr("data-role", "dot").attr("data-color", color)
                .attr("cx", x(at)).attr("cy", y(value))
                .attr("r", spec.dotRadius ?? 2.5)
                .style("fill", color)
                .style("opacity", spec.dotOpacity ?? 0.25);
        }
        for (const line of lines) {
            svg.append("path")
                .attr("data-role", "mean").attr("data-color", line.color)
                .attr("d", d3.line()
                    .x(stat => x(stat.at))
                    .y(stat => y(stat.mean))(line.stats))
                .style("fill", "none")
                .style("stroke", line.color)
                .style("stroke-width", spec.lineWidth)
                .style("opacity", spec.lineOpacity ?? 0.85);
        }

        return svg.node();
    },
};
