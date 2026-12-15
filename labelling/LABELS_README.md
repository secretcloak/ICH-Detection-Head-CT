# CQ500 artefact / mimic / image-quality labels (`labels.csv`)

Source: these labels were made with AI assistance (visual review of contact sheets), as disclosed in Section 9 of the report. They are not radiologist reads.

- Scope: all 443 CQ500 thick-slice scans that have a contact sheet (ids 0–450, except 120, 150, 163, 172, 189, 237, 313 and 325, which have no sheet).
- Method: visual review of each scan's contact sheet (brain window on top, bone window below), made on 2026-12-11.
  The labeller did not see bleed labels, model predictions or the heuristic draft labels. The comparison with the heuristic was done afterwards.
- Classes are the ones in GUIDE.txt (artefact / mimic / image_quality).
- Counts:
  - artefact: none 399, metal 17, noise 12, other 11, streak 4, motion 0
  - mimic: calcification 221, none 217, tumour/mass 2, dense vessel/dural 2, other 1
  - quality: good 413, fair 25, poor 5
- Agreement with the heuristic draft (`auto_labels.csv`):
  - 86.7% exact class match, Cohen's kappa 0.37
  - 89.8% agreement on whether an artefact is present at all
  - The main disagreements are 14 heuristic "motion" flags that couldn't be seen at sheet resolution, and dental metal with no streak reaching the brain.
- Limitations:
  - The sheets are downsampled, so subtle motion and noise can be missed.
  - Streak calls and small calcifications have low confidence; these rows are marked "low confidence" in the notes.
  - The labels are not clinical ground truth.
- Five scans are mostly non-head series (whole-body or chest), labelled other/poor: 43, 125, 136, 173, 345. Consider excluding them, or reporting them separately.
- Suggested check, if time allows: a human should review the 59 scans where the AI label and the heuristic disagree.
