# src/group_to_sentences.py
import sys
import json

def group_lines(regions, y_thresh=15):
    """
    regions: list of dicts with keys: bbox=[x1,y1,x2,y2], text
    """
    lines = []

    # sort by top y
    regions = sorted(regions, key=lambda r: r["bbox"][1])

    for r in regions:
        x1, y1, x2, y2 = r["bbox"]
        placed = False

        for line in lines:
            # same line if y close
            if abs(line["y"] - y1) < y_thresh:
                line["items"].append(r)
                placed = True
                break

        if not placed:
            lines.append({
                "y": y1,
                "items": [r]
            })

    # sort words left→right and join
    sentences = []
    for line in lines:
        line["items"].sort(key=lambda r: r["bbox"][0])
        sentence = " ".join(r["text"] for r in line["items"])
        sentences.append(sentence)

    return sentences


if __name__ == "__main__":
    # read JSON from stdin
    regions = json.load(sys.stdin)

    sentences = group_lines(regions)

    for s in sentences:
        print(s)
