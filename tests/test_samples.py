import pandas as pd
import pytest

from mapk_twin import samples


def cs(ids):
    return pd.DataFrame({"SAMPLE_ID": ids, "PATIENT_ID": [i[:12] for i in ids]})


def test_barcode_parsing_keeps_patient_and_sample_distinct():
    p = samples.parse_barcode("TCGA-05-4244-01A-01D-1105-08")
    assert p["patient_id"] == "TCGA-05-4244" and p["sample_type_code"] == "01" and p["vial"] == "A"
    assert samples.parse_barcode("TCGA-05-4244-01")["vial"] == ""
    assert not samples.parse_barcode("NOT-A-BARCODE")["valid"]


def test_sample_without_mutations_is_in_master_and_selected():
    m = samples.build_sample_master(cs(["TCGA-AA-0001-01", "TCGA-AA-0002-01"]))  # no mutation data involved at all
    assert m["selected"].all() and len(m) == 2


def test_primary_preferred_over_metastatic_and_reason_recorded():
    m = samples.build_sample_master(cs(["TCGA-AA-0001-06", "TCGA-AA-0001-01"]))
    sel = m[m["selected"]]
    assert list(sel["sample_id"]) == ["TCGA-AA-0001-01"]
    met = m[m["sample_id"] == "TCGA-AA-0001-06"].iloc[0]
    assert met["exclusion_reason"].startswith("SAMPLE_TYPE_NOT_ELIGIBLE:06")


def test_metastasis_only_patient_has_no_selected_sample_by_default():
    m = samples.build_sample_master(cs(["TCGA-AA-0002-06"]))
    assert not m["selected"].any()
    m2 = samples.build_sample_master(cs(["TCGA-AA-0002-06"]), policy=samples.SelectionPolicy(("01", "06")))
    assert m2["selected"].all()


def test_normal_samples_excluded():
    m = samples.build_sample_master(cs(["TCGA-AA-0003-11"]))
    assert "Solid Tissue Normal" in m.loc[0, "exclusion_reason"]


def test_multiple_primary_vials_tiebreak_prefers_sequenced_then_vial():
    ids = ["TCGA-AA-0004-01A", "TCGA-AA-0004-01B"]
    m = samples.build_sample_master(cs(ids), sequenced_ids={"TCGA-AA-0004-01B"})
    assert list(m.loc[m["selected"], "sample_id"]) == ["TCGA-AA-0004-01B"]
    m = samples.build_sample_master(cs(ids), sequenced_ids=set(ids))
    assert list(m.loc[m["selected"], "sample_id"]) == ["TCGA-AA-0004-01A"]
    assert m["exclusion_reason"].str.startswith("NOT_SELECTED_OTHER_SAMPLE_PREFERRED").sum() == 1


def test_one_selected_per_patient_and_every_exclusion_has_reason():
    ids = ["TCGA-AA-0005-01", "TCGA-AA-0005-05", "TCGA-AA-0005-06", "TCGA-AA-0006-01"]
    m = samples.build_sample_master(cs(ids))
    assert m[m["selected"]]["patient_id"].is_unique
    assert (m.loc[~m["selected"], "exclusion_reason"] != "").all()
    assert m.loc[m["sample_id"] == "TCGA-AA-0005-01", "selected"].item()  # 01 beats 05


def test_unparseable_barcode_and_patient_mismatch_excluded():
    df = pd.DataFrame({"SAMPLE_ID": ["weird", "TCGA-AA-0007-01"], "PATIENT_ID": ["weird", "TCGA-AA-9999"]})
    m = samples.build_sample_master(df)
    assert set(m["exclusion_reason"]) == {"UNPARSEABLE_BARCODE", "PATIENT_ID_MISMATCH_BARCODE_VS_CLINICAL"}


def test_duplicate_sample_ids_rejected():
    with pytest.raises(ValueError):
        samples.build_sample_master(cs(["TCGA-AA-0001-01", "TCGA-AA-0001-01"]))


def test_counts_are_computed_not_hardcoded():
    m = samples.build_sample_master(cs(["TCGA-AA-0001-01", "TCGA-AA-0001-06", "TCGA-AA-0002-11"]), sequenced_ids={"TCGA-AA-0001-01"})
    c = dict(samples.cohort_counts(m).values)
    assert c["samples_in_clinical_sample_file"] == 3 and c["eligible_selected_samples"] == 1
    assert c["selected_samples_in_sequenced_list"] == 1


def test_comment_lines_skipped_without_truncating_hash_in_data(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("#meta\n#meta2\nA\tB\nx#y\tz\n")
    df = samples.read_cbio_table(f)
    assert df.loc[0, "A"] == "x#y"
