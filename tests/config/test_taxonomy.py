import json

import pytest

from audioanalysis.config.environment import capture_settings
from audioanalysis.config.taxonomy import (
    DEFAULT_FOLDER_TAXONOMY_PATH,
    load_folder_taxonomy_config,
    load_folder_template,
    resolve_folder_taxonomy_path,
)
from audioanalysis.core.taxonomy import (
    FolderTaxonomyConfigError,
    build_folder_classification_result,
    merge_folder_classifications,
    validate_folder_classification,
)
from audioanalysis.processing.prompts import build_folder_classification_prompts


def _minimal_config(tmp_path, *, settings=None, services=None):
    config_path = tmp_path / "folder_taxonomy.json"
    example_path = tmp_path / "example.json"
    example_path.write_text(
        json.dumps({"folder_classification": {"labels": []}}),
        encoding="utf-8",
    )
    config_path.write_text(
        json.dumps(
            {
                "classification_prompt": "Liste:\n{label_list}\n\n{example}",
                "classification_system_prompt": "JSON only.",
                "example_file": "example.json",
                "min_primary_confidence": 0.65,
                "min_candidate_confidence": 0.35,
                "unknown_label_id": "unbekannt",
                "categories": [
                    {
                        "id": "arbeit",
                        "label": "Arbeit",
                        "description": "Beruflich",
                        "labels": [
                            {
                                "id": "softwareentwicklung",
                                "label": "Softwareentwicklung",
                                "description": "IT",
                                "folder": "Arbeit/Softwareentwicklung",
                            }
                        ],
                    }
                ],
                "unknown": {
                    "id": "unbekannt",
                    "label": "Unbekannt",
                    "description": "Fallback",
                    "folder": "_unbekannt",
                },
            }
        ),
        encoding="utf-8",
    )
    return load_folder_taxonomy_config(config_path, settings=capture_settings())


def test_load_folder_taxonomy_config(tmp_path):
    config = _minimal_config(tmp_path)
    assert config["unknown_label_id"] == "unbekannt"
    assert len(config["labels"]) == 2


def test_validate_folder_classification_assigns_primary_above_threshold(tmp_path):
    config = _minimal_config(tmp_path)
    payload = {
        "folder_classification": {
            "labels": [
                {"id": "softwareentwicklung", "confidence": 0.9, "rationale": "Aufgabenportal"},
                {"id": "unbekannt", "confidence": 0.05, "rationale": ""},
            ]
        }
    }
    validated = validate_folder_classification(payload, config, settings=capture_settings())
    assert validated["primary"] is not None
    assert validated["primary"]["id"] == "softwareentwicklung"
    assert validated["primary"]["assigned"] is True
    assert len(validated["candidates"]) == 1


def test_validate_folder_classification_skips_primary_below_threshold(tmp_path):
    config = _minimal_config(tmp_path)
    payload = {
        "folder_classification": {
            "labels": [
                {"id": "softwareentwicklung", "confidence": 0.5, "rationale": "schwach"},
            ]
        }
    }
    validated = validate_folder_classification(payload, config, settings=capture_settings())
    assert validated["primary"] is None
    assert len(validated["candidates"]) == 1
    assert validated["candidates"][0]["confidence"] == 0.5


def test_merge_folder_classifications_takes_max_confidence(tmp_path):
    config = _minimal_config(tmp_path)
    merged = merge_folder_classifications(
        [
            {
                "labels": [
                    {
                        "id": "softwareentwicklung",
                        "confidence": 0.4,
                        "rationale": "Teil A",
                    }
                ]
            },
            {
                "labels": [
                    {
                        "id": "softwareentwicklung",
                        "confidence": 0.85,
                        "rationale": "Teil B",
                    }
                ]
            },
        ],
        config,
        settings=capture_settings(),
    )
    by_id = {item["id"]: item for item in merged["labels"]}
    assert by_id["softwareentwicklung"]["confidence"] == 0.85
    assert merged["primary"]["confidence"] == 0.85
    assert "Teil A" in by_id["softwareentwicklung"]["rationale"]
    assert "Teil B" in by_id["softwareentwicklung"]["rationale"]


def test_build_folder_classification_result_includes_unknown_meta(tmp_path):
    config = _minimal_config(tmp_path)
    result = build_folder_classification_result(
        {
            "labels": [
                {"id": "softwareentwicklung", "confidence": 0.8, "rationale": "ok"},
            ]
        },
        config,
        settings=capture_settings(),
    )
    assert result["unknown"]["folder"] == "_unbekannt"
    assert result["schema_version"] == 1


def test_missing_label_in_payload_raises(tmp_path):
    config = _minimal_config(tmp_path)
    with pytest.raises(FolderTaxonomyConfigError, match="Unknown folder label id"):
        validate_folder_classification(
            {"folder_classification": {"labels": [{"id": "nope", "confidence": 1}]}},
            config,
            settings=capture_settings(),
        )


def test_builtin_default_and_example(monkeypatch):
    monkeypatch.delenv("FOLDER_TAXONOMY_PATH", raising=False)
    config = load_folder_taxonomy_config(settings=capture_settings())
    assert config["schema_version"] == 1
    assert config["min_primary_confidence"] == 0.65
    assert config["min_candidate_confidence"] == 0.35
    assert {label.id for label in config["labels"]} == {
        "projekt_alpha",
        "projekt_beta",
        "team_daily",
        "team_refinement",
        "team_planung",
        "privat_allgemein",
        "unbekannt",
    }
    _, prompt = build_folder_classification_prompts(
        "Test", template=load_folder_template(None, settings=capture_settings())
    )
    assert "Meetings/Daily" in prompt
    assert '"id": "team_daily"' in prompt


def test_taxonomy_path_priority(monkeypatch, tmp_path):
    monkeypatch.delenv("FOLDER_TAXONOMY_PATH", raising=False)
    assert resolve_folder_taxonomy_path(settings=capture_settings()) == DEFAULT_FOLDER_TAXONOMY_PATH
    env_path = tmp_path / "env.json"
    explicit = tmp_path / "explicit.json"
    monkeypatch.setenv("FOLDER_TAXONOMY_PATH", str(env_path))
    assert resolve_folder_taxonomy_path(settings=capture_settings()) == env_path
    assert resolve_folder_taxonomy_path(explicit, settings=capture_settings()) == explicit
