"""CPU checks for instance splitting, slice linking and scoring.

PYTHONPATH=. python tests/test_instances.py"""
import numpy as np

from ich.instances import link_slices, score_dataset, split_label_volume, unet_bleeds


def toy():
    lab = np.zeros((10, 64, 64), np.int16)
    lab[2:6, 10:20, 10:20] = 5            # subdural bleed
    lab[3:5, 40:50, 40:50] = 2            # intraparenchymal bleed
    lab[7:9, 40:50, 40:50] = 2            # a second, separate intraparenchymal bleed
    lab[5, 30, 30] = 4                    # 1-pixel speck: below 3 mm, ignored
    return lab


def test_split():
    b = split_label_volume(toy(), voxel_ml=0.002, pix_mm=1.0)
    assert sorted(x.cls for x in b) == [2, 2, 5], [x.cls for x in b]
    print("split: 3 bleeds (speck ignored)")


def test_perfect_and_empty():
    gt = split_label_volume(toy(), 0.002, 1.0)
    s = score_dataset([(gt, gt)])
    assert s["all_f1"] == 1.0 and s["all_ap"] == 1.0 and abs(s["all_pq"] - 1) < 1e-9
    s0 = score_dataset([([], gt)])
    assert s0["all_f1"] == 0.0 and s0["all_recall"] == 0.0
    print("scores: perfect = 1, empty prediction = 0")


def test_unet_route():
    lab = toy(); prob = np.zeros((10, 6, 64, 64), np.float32)
    for c in range(6):
        prob[:, c] = (lab == c) * 0.9 + 0.02
    b = unet_bleeds(prob, 0.002, 1.0)
    assert sorted(x.cls for x in b) == [2, 2, 5]
    print("U-Net route recovers the 3 bleeds")


def test_linking():
    lab = toy()
    dets = [[{"cls": c, "score": 0.9, "mask": lab[z] == c} for c in (2, 5) if (lab[z] == c).any()] for z in range(10)]
    b = link_slices(dets, lab.shape, 0.002, 1.0)
    assert sorted(x.cls for x in b) == [2, 2, 5], [x.cls for x in b]
    gt = split_label_volume(lab, 0.002, 1.0)
    assert score_dataset([(b, gt)])["all_f1"] == 1.0
    print("Mask R-CNN route: slice detections link into the 3 bleeds")


if __name__ == "__main__":
    test_split(); test_perfect_and_empty(); test_unet_route(); test_linking()
    print("ALL INSTANCE TESTS PASSED")


def test_failure_types():
    from ich.instances import Bleed
    from ich.seg_failures import classify
    def box(z0, z1, r0, r1, c0, c1, cls=2):
        m = np.zeros((6, 40, 40), bool); m[z0:z1, r0:r1, c0:c1] = True
        return Bleed(cls, m, 1.0, float(m.sum()))
    gt = [box(0, 3, 0, 10, 0, 10), box(0, 3, 0, 10, 12, 22), box(0, 3, 25, 38, 0, 20), box(4, 6, 30, 36, 30, 36),
          box(0, 3, 30, 36, 30, 36, cls=5)]
    pred = [box(0, 3, 0, 10, 0, 22),                                # matches gt 0 (IoU 0.45); gt 1 counts as merged
            box(0, 3, 25, 26, 0, 20), box(0, 3, 37, 38, 0, 20),     # two thin pieces inside gt 2, each IoU < 0.1 -> split
            box(0, 3, 30, 36, 30, 36, cls=3),                       # same place as gt 4, wrong subtype
            box(0, 2, 0, 3, 36, 40)]                                # touches nothing -> false alarm
    g, p = classify(pred, gt, 0.1)
    assert [r["outcome"] for r in g] == ["found", "merged", "split", "missed", "wrong subtype"], g
    assert [r["outcome"] for r in p][-1] == "false alarm"
    g, p = classify(gt, gt, 0.1)
    assert all(r["outcome"] == "found" for r in g) and all(r["outcome"] == "matched" for r in p)
