import json

import pytest

import audioanalysis.adapters.llm.completion as llm_completion
from audioanalysis.adapters.storage.folders import save_folder_classification
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.processing import folders as folder_classifier_module
from audioanalysis.processing.folders import (
    pipeline_folder_classification_enabled,
    should_run_folder_classification,
)


def test_should_run_folder_classification_skips_unklar(monkeypatch):
    monkeypatch.setenv("PIPELINE_FOLDER_CLASSIFICATION_ENABLED", "true")
    assert (
        should_run_folder_classification("geschaeftlich_softdev", settings=capture_settings())
        is True
    )
    assert should_run_folder_classification("unklar", settings=capture_settings()) is False
    assert (
        should_run_folder_classification("privat", is_failure=True, settings=capture_settings())
        is False
    )


def test_pipeline_folder_classification_enabled_default_true(monkeypatch):
    monkeypatch.delenv("PIPELINE_FOLDER_CLASSIFICATION_ENABLED", raising=False)
    assert pipeline_folder_classification_enabled(settings=capture_settings()) is True


def test_save_folder_classification_writes_file(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    data = {
        "schema_version": 1,
        "primary": None,
        "candidates": [],
        "labels": [],
    }
    path = save_folder_classification(data, run_dir=run_dir)
    assert path.name == "folder_classification.json"
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_classify_transcript_folders_mocked(monkeypatch, tmp_path):
    config = tmp_path / "taxonomy.json"
    example = tmp_path / "example.json"
    example.write_text(json.dumps({"folder_classification": {"labels": []}}), encoding="utf-8")
    config.write_text(
        json.dumps(
            {
                "classification_prompt": "{label_list}\n{example}",
                "classification_system_prompt": "json",
                "example_file": "example.json",
                "min_primary_confidence": 0.65,
                "min_candidate_confidence": 0.35,
                "categories": [
                    {
                        "id": "arbeit",
                        "label": "Arbeit",
                        "description": "x",
                        "labels": [
                            {
                                "id": "softwareentwicklung",
                                "label": "Softwareentwicklung",
                                "description": "y",
                                "folder": "Arbeit/Softwareentwicklung",
                            }
                        ],
                    }
                ],
                "unknown": {
                    "id": "unbekannt",
                    "label": "Unbekannt",
                    "description": "z",
                    "folder": "_unbekannt",
                },
            }
        ),
        encoding="utf-8",
    )

    def fake_complete_json(*_args, **_kwargs):
        return json.dumps(
            {
                "folder_classification": {
                    "labels": [
                        {
                            "id": "softwareentwicklung",
                            "confidence": 0.91,
                            "rationale": "Meeting Aufgabenportal",
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr(
        llm_completion,
        "complete_json",
        fake_complete_json,
    )

    result = folder_classifier_module.classify_transcript_folders(
        "Wir besprechen Aufgabenportal.",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )
    assert result["primary"]["folder"] == "Arbeit/Softwareentwicklung"
    assert result["primary"]["confidence"] == pytest.approx(0.91)
