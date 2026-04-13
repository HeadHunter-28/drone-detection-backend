import numpy as np

def iou(b1, b2):
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)

def wbf(all_boxes, all_scores, all_labels, iou_thr=0.50, skip_box_thr=0.01):
    boxes  = np.concatenate(all_boxes,  axis=0) if any(len(b) > 0 for b in all_boxes)  else np.zeros((0, 4))
    scores = np.concatenate(all_scores, axis=0) if any(len(s) > 0 for s in all_scores) else np.zeros(0)
    labels = np.concatenate(all_labels, axis=0) if any(len(l) > 0 for l in all_labels) else np.zeros(0, int)

    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)

    keep = scores >= skip_box_thr
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

    order = np.argsort(-scores)
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    clusters_b, clusters_s, clusters_l = [], [], []
    for i in range(len(boxes)):
        matched = -1
        for j, (cb, cs_, cl) in enumerate(zip(clusters_b, clusters_s, clusters_l)):
            rep_box = np.average(cb, axis=0, weights=cs_)
            if cl[0] == labels[i] and iou(rep_box, boxes[i]) >= iou_thr:
                matched = j
                break
        if matched >= 0:
            clusters_b[matched].append(boxes[i])
            clusters_s[matched].append(scores[i])
            clusters_l[matched].append(labels[i])
        else:
            clusters_b.append([boxes[i]])
            clusters_s.append([scores[i]])
            clusters_l.append([labels[i]])

    out_boxes, out_scores, out_labels = [], [], []
    for cb, cs_, cl in zip(clusters_b, clusters_s, clusters_l):
        w = np.array(cs_)
        out_boxes.append(np.average(cb, axis=0, weights=w))
        out_scores.append(float(np.mean(w)))
        out_labels.append(int(np.bincount(cl).argmax()))

    return np.array(out_boxes), np.array(out_scores), np.array(out_labels, int)
