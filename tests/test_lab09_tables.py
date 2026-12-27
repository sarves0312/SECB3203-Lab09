import pandas as pd

from tables import clean_expression


def test_clean_expression_does_not_modify_input():
    raw = pd.DataFrame(
        {
            "sample": [" s01 ", "S01", "s02"],
            "condition": ["Treated ", "TREATED", "control"],
            "gene_A": ["10", "NA", "-1"],
            "gene_B": ["2.0", "4.0", "6.0"],
        }
    )
    snapshot = raw.copy(deep=True)

    cleaned, _ = clean_expression(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert list(cleaned.columns) == list(raw.columns)


def test_clean_expression_dedup_prefers_fewer_missing_and_order():
    raw = pd.DataFrame(
        {
            "sample": ["s01", " S01 ", "s02", "s03"],
            "condition": ["treated", "TREATED", " placebo ", "control"],
            "gene_A": ["NA", "10.0", "5.0", "NA"],
            "gene_B": ["NA", "20.0", "5.0", "30.0"],
        }
    )

    cleaned, log = clean_expression(raw)

    assert log["duplicates_removed"] == 1
    assert log["invalid_removed"] == 1
    assert log["missing_filled"] == 1
    assert cleaned["sample"].tolist() == ["S01", "S03"]
    assert cleaned.loc[cleaned["sample"] == "S03", "gene_A"].iloc[0] == 10.0


def test_clean_expression_is_idempotent():
    raw = pd.DataFrame(
        {
            "sample": ["S01", "S02"],
            "condition": ["treated", "control"],
            "gene_A": [1.0, 3.0],
            "gene_B": [2.0, 4.0],
        }
    )

    once, _ = clean_expression(raw)
    twice, log_second = clean_expression(once)

    pd.testing.assert_frame_equal(once, twice)
    assert log_second == {
        "rows_in": 2,
        "rows_out": 2,
        "duplicates_removed": 0,
        "invalid_removed": 0,
        "missing_filled": 0,
    }