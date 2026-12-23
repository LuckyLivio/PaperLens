"""Infer title spans from the body column anchors and actual PDF ruling extents."""

import itertools
from bisect import bisect_right
from collections import Counter
from statistics import median

from .layout_regions import combine, phrases
from .layout_values import FLAGS, measurement


def _bounds(y, rules):
    i = bisect_right(rules, y)
    return (rules[max(0, i - 1)], rules[min(len(rules) - 1, i)])


def _marked(prefix, stub):
    """Name only observed marks. Empty cells are not assumed to mean 'off'."""
    if not stub:
        return None
    names = [w for w in stub if abs(w.y - stub[-1].y) < 0.35 * w.height]
    result = []
    for word in prefix:
        if word.text in FLAGS:
            nearest = min(names, key=lambda h: abs(h.x - word.x))
            if abs(nearest.x - word.x) > max(
                nearest.height, (nearest.x1 - nearest.x0) / 2
            ):
                return None
            result.append(nearest)
        result.append(word)
    return result


def row_names(rows, stub, grid):
    if any(w.text in FLAGS for prefix, _ in rows for w in prefix):
        return [_marked(prefix, stub) for prefix, _ in rows]
    labels = [phrases(prefix) for prefix, _ in rows]
    positions = [_bounds(values[0].y, grid.rules) for _, values in rows]
    explicit = [i for i, p in enumerate(labels) if len(p) > 1]
    boundary = min(p[-1].x0 for p in labels)
    # A spanning label belongs to the rows on its right, never other grids.
    if (
        len(explicit) >= 2
        and len(explicit) < len(labels)
        and all(labels[i][-2].x1 < boundary for i in explicit)
    ):
        sections = {}
        for i in explicit:
            sections.setdefault(positions[i], []).append(i)
        if len(sections) == len(explicit):
            # Includes centered labels (often printed beside a middle row).
            labels = [
                [*labels[sections[band][0]][:-1], parts[-1]]
                if band in sections
                else parts
                for parts, band in zip(labels, positions, strict=True)
            ]
        elif explicit[0] == 0:
            inherited = []
            for i, parts in enumerate(labels):
                if i and positions[i - 1] != positions[i]:
                    inherited = []
                if len(parts) > 1:
                    inherited = parts[:-1]
                labels[i] = [*inherited, parts[-1]]
    for i, (lo, hi) in enumerate(positions):
        side = [w for w in grid.rotated if lo < w.y < hi and w.x1 < boundary]
        if len(side) == 1:
            labels[i].insert(0, side[0])
    return labels


def _spans(heads, centers):
    """Ordered nonempty parent spans minimizing offset to each child run centre."""
    if len(heads) == 1:
        return [heads[0]] * len(centers)
    possible = {0: (0, [])}
    for h, parent in enumerate(heads):
        new = {}
        for start, (cost, path) in possible.items():
            for stop in range(start + 1, len(centers) - len(heads) + h + 2):
                x = (centers[start] + centers[stop - 1]) / 2
                error = cost + (parent.x - x) ** 2
                if stop not in new or error < new[stop][0]:
                    new[stop] = (error, path + [parent] * (stop - start))
        possible = new
    return possible[len(centers)][1]


def _enclosed(header, centers, verticals):
    """Use vertical separators for wrapped, independently centred labels."""
    if len(centers) < 2 or len(header) < 2:
        return
    ys = [w.y for row in header for w in row]
    boundaries = sorted(
        {
            round(x, 1)
            for x, y0, y1 in verticals
            if y0 <= min(ys) + 0.6 and y1 >= max(ys) - 0.6
        }
    )
    if not boundaries:
        return
    slots = []
    for x in centers:
        left = max((v for v in boundaries if v < x), default=None)
        right = min((v for v in boundaries if v > x), default=float("inf"))
        if left is None or slots and left <= slots[-1][0]:
            return
        group = [w for line in header for w in line if left < w.x < right]
        if not group:
            return
        # Preserve smaller stacked notation after the label, without inferring
        # a mathematical operator from glyphs alone.
        text_size = max(w.height for w in group)
        group.sort(key=lambda w: w.height < 0.8 * text_size)
        slots.append((left, combine(group)))
    return [[label] for _, label in slots], [
        w for line in header for w in line if w.x < slots[0][0]
    ]


def _leaf(groups, centers):
    nearest = {}
    for word in groups:
        i = min(range(len(centers)), key=lambda col: abs(centers[col] - word.x))
        nearest.setdefault(i, []).append(word)
    return {i: combine(parts) for i, parts in nearest.items()}


def _parents(heads, centers, grid):
    y = median(w.y for w in heads)
    height = median(w.height for w in heads)
    bounds = {x for x, y0, y1 in grid.verticals if y0 < y < y1}
    for a, j, b in grid.short_rules:
        if 0 < j - y < 1.4 * height:
            bounds.update([a, b])
    # The portion left blank in a high-level header is deliberately left
    # unqualified. Adjacent parent text must not fill a separate one-row field.
    limits = [-float("inf"), *sorted(bounds), float("inf")]
    assignments = {}
    for left, right in itertools.pairwise(limits):
        columns = [i for i, x in enumerate(centers) if left <= x < right]
        words = [w for w in heads if left <= w.x < right]
        if not columns or not words:
            continue
        if len(words) > len(columns):
            assignments.update(_leaf(words, centers))
        else:
            assignments.update(
                zip(columns, _spans(words, [centers[i] for i in columns]), strict=True)
            )
    return assignments


def headings(header, centers, cutoff, grid):
    frames = _enclosed(header, centers, grid.verticals)
    if frames:
        return frames
    layers = [[] for _ in centers]
    stub = []
    last_y = None
    for line in reversed(header):
        groups = phrases(line)
        heads = [g for g in groups if g.x > cutoff]
        stub[:0] = [g for g in groups if g.x <= cutoff]
        if not heads:
            continue
        direct = _leaf(heads, centers)
        y = median(w.y for w in heads)
        h = median(w.height for w in heads)
        # Vertically centered labels in the same header level coexist with
        # multi-line entries. Keep their words at the nearest value anchor.
        fills_holes = all(not layers[i] for i in direct)
        wraps = last_y is not None and 0 < last_y - y < 0.83 * h
        ruled = any(
            0 < j - y < 1.4 * h and any(a <= w.x <= b for w in heads)
            for a, j, b in grid.short_rules
        )
        if (
            len(heads) < len(centers)
            and len(header) > 1
            and not ruled
            and (fills_holes or wraps)
            and (
                last_y is not None
                or len(heads) >= len(centers) / 2
                or len(header) >= 3
                and len(heads) >= 2
                and h > 0
                and any(0 < y - w.y < 0.85 * h for w in header[-2])
            )
        ):
            assignment = direct
        elif len(heads) == len(centers):
            assignment = dict(enumerate(heads))
        else:
            assignment = _parents(heads, centers, grid)
        for i, w in assignment.items():
            layers[i].insert(0, w)
        last_y = y
    return layers, stub


def right_conditions(content, grid):
    """Separate supported trailing row conditions, without filling blank cells.

    Only split a numeric condition at a repeated short rail with an independent
    heading and one observed entry per group. A wrapped text column must have
    a separate fragment in every ruled row. Retain both labels and values.
    """

    def cut(x, numeric):
        side = {}
        main = []
        for line in content:
            keep = [w for w in line if w.x < x]
            if keep:
                main.append(keep)
            rest = [w for w in line if w.x >= x]
            if rest:
                side.setdefault(_bounds(rest[0].y, grid.rules), []).append(
                    combine(rest)
                )
        header = side.pop((grid.rules[0], grid.rules[1]), [])
        if not header or len(side) != len(grid.rules) - 2 or len(side) < 2:
            return
        if numeric:
            if not all(
                len(group) == 1 and measurement(group[0].text)
                for group in side.values()
            ):
                return
        elif not all(
            len(group) >= 2 and any(len(word.text) > 8 for word in group)
            for group in side.values()
        ):
            return
        name = combine(header)
        return main, {bounds: [name, combine(group)] for bounds, group in side.items()}

    left, _, right, _ = grid.area
    cuts = Counter(
        b
        for a, _, b in grid.short_rules
        if abs(a - left) < 3 and b > left + 0.6 * (right - left)
    )
    if cuts and cuts.most_common(1)[0][1] >= 2:
        found = cut(cuts.most_common(1)[0][0], True)
        if found:
            return found
    # An isolated hanging text column to the right of an otherwise consistent
    # numeric grid, with its own line wraps and a supporting column title.
    if len(grid.rules) >= 4:
        hanging = [
            line[0].x0 for line in content if line[0].x0 > left + 0.6 * (right - left)
        ]
        if len(hanging) >= 2:
            found = cut(min(hanging) - 1, False)
            if found:
                return found
    return content, {}


def condition_for(y, conditions, grid):
    return conditions.get(_bounds(y, grid.rules), [])
