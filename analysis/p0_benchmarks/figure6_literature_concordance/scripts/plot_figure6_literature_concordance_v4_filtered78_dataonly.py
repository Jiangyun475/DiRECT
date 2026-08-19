#!/usr/bin/env python3
"""Regenerate Figure 6 v4 with the audited 78-event data only.

All plotting functions, coordinates, typography, colors, and export settings are
imported unchanged from the original v4 script. This wrapper changes only the
input table and output basename, and validates the audited data before drawing.
"""
from __future__ import annotations

from pathlib import Path

import plot_figure6_literature_concordance_v4 as v4


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
v4.INPUT = (
    ROOT
    / "05_BASELINES_ABLATIONS/paper_me/SI_literature_validation_90"
    / "rebuild_20260723/filtered_original90_78/original90_filtered_78_scored.csv"
)
v4.OUT_BASENAME = "figure6_literature_concordance_v4_filtered78"


def validate_audited_data() -> None:
    """Fail loudly if the plotted dataset is not the frozen 60/78 audit set."""
    df = v4.load_data()
    assert len(df) == 78
    assert df["pmid"].nunique() == 40
    assert df["match_i"].sum() == 60
    assert df["lit_direction"].value_counts().to_dict() == {"up": 39, "down": 39}
    assert df["cell_line"].value_counts().to_dict() == {
        "A375": 21,
        "HT29": 21,
        "A549": 19,
        "MCF7": 17,
    }
    assert df["compound_in_training"].value_counts().to_dict() == {"N": 66, "Y": 12}

    confusion = df.groupby(
        ["lit_direction", "direct_pred_direction"]
    )["event_id"].count().to_dict()
    assert confusion == {
        ("down", "down"): 27,
        ("down", "up"): 12,
        ("up", "down"): 6,
        ("up", "up"): 33,
    }


if __name__ == "__main__":
    validate_audited_data()
    v4.main()
