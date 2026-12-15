from ml_extension.fetch_histology_metadata import classify_histology


def test_explicit_nsclc_adenocarcinoma_is_confirmed_luad():
    raw, field, cls, confidence = classify_histology(
        [("sample.attributes.histopathology", "Lung adenocarcinoma")],
        "Non-Small Cell Lung Carcinoma", "Lung",
    )
    assert raw == "Lung adenocarcinoma"
    assert field == "sample.attributes.histopathology"
    assert cls == "LUAD_CONFIRMED"
    assert confidence == "explicit_cmp_histology_label"


def test_broad_nsclc_alone_stays_unresolved():
    assert classify_histology([], "Non-Small Cell Lung Carcinoma", "Lung")[2] == "NSCLC_HISTOLOGY_UNRESOLVED"


def test_adenosquamous_not_promoted_to_pure_luad():
    result = classify_histology(
        [("sample.attributes.histopathology", "Adenosquamous carcinoma")],
        "Non-Small Cell Lung Carcinoma", "Lung",
    )
    assert result[2] == "NSCLC_HISTOLOGY_UNRESOLVED"


def test_non_lung_adenocarcinoma_not_luad():
    result = classify_histology(
        [("sample.attributes.histopathology", "Adenocarcinoma")],
        "Colorectal Carcinoma", "Large Intestine",
    )
    assert result[2] == "NSCLC_HISTOLOGY_UNRESOLVED"


def test_squamous_and_small_cell_are_not_luad():
    assert classify_histology([("histology", "Squamous cell carcinoma")], "Non-Small Cell Lung Carcinoma", "Lung")[2] == "SQUAMOUS_CELL_LUNG_CARCINOMA"
    assert classify_histology([("histology", "Small cell carcinoma")], "Small Cell Lung Carcinoma", "Lung")[2] == "SMALL_CELL_LUNG_CARCINOMA"


def test_fetch_one_reads_sample_relationship_and_preserves_api_field_source():
    import pandas as pd
    from ml_extension.fetch_histology_metadata import fetch_one

    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return {
                "data": {
                    "id": "SIDMTEST",
                    "attributes": {"names": ["Test line"]},
                    "relationships": {"sample": {"data": {"type": "samples", "id": "SIDS_TEST"}}},
                },
                "included": [
                    {
                        "type": "samples", "id": "SIDS_TEST",
                        "attributes": {"histopathology": "Lung adenocarcinoma"},
                        "relationships": {
                            "tissue": {"data": {"type": "tissues", "id": "tissue_lung"}},
                            "cancer_type": {"data": {"type": "cancer_types", "id": "nsclc"}},
                        },
                    },
                    {"type": "tissues", "id": "tissue_lung", "attributes": {"name": "Lung"}},
                    {"type": "cancer_types", "id": "nsclc", "attributes": {"name": "Non-Small Cell Lung Carcinoma"}},
                ],
            }

    class FakeSession:
        def get(self, url, params, timeout):
            assert url.endswith("/models/SIDMTEST")
            assert "sample.tissue" in params["include"]
            return FakeResponse()

    row = pd.Series({"model_id": "SIDMTEST", "tissue": "Lung", "cancer_type": "Non-Small Cell Lung Carcinoma"})
    result = fetch_one(FakeSession(), row)
    assert result["sample_id"] == "SIDS_TEST"
    assert result["histology_class"] == "LUAD_CONFIRMED"
    assert result["histology_field"] == "sample.attributes.histopathology"
    assert result["histology_api_status"] == "OK"
