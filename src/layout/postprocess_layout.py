
#postprocess_layout.py
import numpy as np

def box_stats(b: np.ndarray):
    xs = b[:, 0]; ys = b[:, 1]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min
    return dict(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, cx=cx, cy=cy, w=w, h=h)

def group_into_lines(boxes, y_tol_factor=0.6):
    """
    boxes: list[np.ndarray] each (4,2)
    returns: list[list[int]] indices per line
    """
    if not boxes:
        return []

    stats = [box_stats(b) for b in boxes]
    med_h = np.median([s["h"] for s in stats]) if stats else 10.0
    y_tol = max(4.0, y_tol_factor * med_h)

    # sort by cy
    order = sorted(range(len(boxes)), key=lambda i: stats[i]["cy"])

    lines = []
    current = [order[0]]
    current_y = stats[order[0]]["cy"]

    for i in order[1:]:
        if abs(stats[i]["cy"] - current_y) <= y_tol:
            current.append(i)
            # update running mean for stability
            current_y = np.mean([stats[j]["cy"] for j in current])
        else:
            lines.append(current)
            current = [i]
            current_y = stats[i]["cy"]
    lines.append(current)

    # sort within each line by x
    for line in lines:
        line.sort(key=lambda i: stats[i]["cx"])

    return lines

def reading_order_boxes(boxes):
    lines = group_into_lines(boxes)
    ordered = []
    for line in lines:
        ordered.extend([boxes[i] for i in line])
    return ordered, lines
