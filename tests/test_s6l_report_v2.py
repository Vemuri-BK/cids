import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s6l_report_v2 as V  # noqa: E402

F = ["split", "cache_id", "qc_risk", "qc_rank", "qc_tier", "auto_volume_ml", "n_comp", "auto_side", "auto_diameter_mm",
     "auto_axial_mm", "axial_slice", "ax_p0", "ax_p1", "auto_index_ml", "total_extent_mm", "auto_t_stage",
     "auto_t_stage_axial", "conventions_disagree", "near_cutoff", "expert_diameter_mm", "dice"]
Row = namedtuple("Row", F)


def test_endpoints():
    pix = np.zeros((20, 20), bool); pix[2:5, 3:15] = True
    p, q, d = V.endpoints_2d(pix)
    assert abs(d - (np.hypot(2, 11) + 1)) < 1e-9                       # corner to opposite corner, +1 mm
    assert abs(np.hypot(*(np.array(p) - np.array(q))) + 1 - d) < 1e-9 and pix[tuple(p)] and pix[tuple(q)]


def test_clinical_report_no_reference_and_empty_wording():
    r = Row("val", "duke_001", 0.12, 40, "LOW", 6.1, 2, -1, 28.4, 24.9, 87, "10,20,87", "30,25,87", 5.0, 41.0,
            "T2", "T2", False, False, 30.0, 0.91)
    t = V.clinical_text(r, 120, V.provenance_for("val", type("A", (), {"val_ckpt": "x.pt"})))
    assert "left" in t and "Segmented components (>= 0.1 ml): 2" in t and "Total extent" in t
    assert "expert" not in t.lower() and "dice" not in t.lower() and "T0" not in t
    assert "not a probability of error" in t and "not a clinical stage" in t
    e = r._replace(auto_volume_ml=0.0, n_comp=0, auto_t_stage="T0", auto_t_stage_axial="T0")
    te = V.clinical_text(e, 120, ["p"])
    assert "TARGET NOT SEGMENTED" in te and "REVIEW REQUIRED" in te and "T0" not in te
    assert "does NOT indicate absence of disease" in te
