# Auswertungen hinzufügen und kaskadieren

Die lokale Aufnahme-Pipeline und `resume` verwenden dieselbe Auswertungsregistry.
Die Vorverarbeitung liefert ein bereinigtes Transkript, Sprache und Kontextklassifikation.
Danach bestimmen registrierte Auswertungen ihre benötigten Vorstufen. Jede Vorstufe
läuft je Aufnahme und Ausführung höchstens einmal. Konfigurationen werden vor ASR
und Modell-Preflight auf unbekannte IDs, doppelte Definitionen und Zyklen geprüft.

## Prompt-Auswertungen konfigurieren

Eine eigene JSON-Datei reicht für zusätzliche Markdown- oder JSON-Auswertungen:

```json
{
  "evaluations": [
    {
      "id": "facts",
      "enabled": false,
      "format": "json",
      "required_fields": ["decisions"],
      "prompt": "Extrahiere belegte Entscheidungen. Antworte als JSON-Objekt mit decisions als Liste."
    },
    {
      "id": "risks",
      "depends_on": ["facts"],
      "include_transcript": false,
      "prompt": "Untersuche die Entscheidungen in evaluations.facts auf Risiken. Kennzeichne Schlussfolgerungen. Ausgabe als Markdown."
    },
    {
      "id": "next_steps",
      "depends_on": ["facts", "risks"],
      "include_transcript": false,
      "prompt": "Erstelle nächste Schritte auf Basis von evaluations.facts und evaluations.risks. Ausgabe als Markdown."
    }
  ]
}
```

```sh
audioanalysis run recordings.zip --evaluations-config /path/to/evaluations.json
audioanalysis resume /path/to/run --steps next_steps --evaluations-config /path/to/evaluations.json
```

Alternativ wählt `evaluations_config` im Workflow-JSON die Datei; der Pfad ist relativ
zum Workflow-JSON. Die Umgebung verwendet `AUDIOANALYSIS_EVALUATIONS_CONFIG`.
`--evaluations-config false` deaktiviert die zusätzliche Konfiguration.
Auch `doctor`, `job start`, Inbox und Scheduler verwenden diese Workflow-Auflösung.
`doctor` zeigt zusätzlich die verfügbaren IDs und den aktiven Auswertungsplan.

Der Modellinput ist ein JSON-Objekt mit `language`, `context_id`, optional `transcript`
und `evaluations`, einer Zuordnung von Vorgänger-ID zu Ergebnisinhalt. Mehrere
Vorgänger ermöglichen das Zusammenführen verschiedener Auswertungen.
`include_transcript: false` übergibt nur Metadaten und Vorgängerergebnisse.

`enabled` steuert die automatische Auswahl (Default true). Eine benötigte Vorstufe
wird auch bei `enabled: false` ausgeführt. Eine explizite Resume-Auswahl aktiviert
sie ebenfalls. `depends_on` darf auch eingebaute IDs nennen: `folders`, `tagging`,
`analysis`, `topics`, `requirements`. Ihre bestehenden Schalter steuern weiterhin
die automatische Auswahl. Kontextregeln bleiben auch bei expliziter Auswahl aktiv.
Die Anforderungsextraktion verwendet `topics` als Vorstufe und übernimmt deren Ergebnis.

Die Auswertungs-ID ist standardmäßig auch der Modellschritt im Run-Profil. Mit
`"model_step": "analyze_transcript"` lässt sich ein bestehendes Routing verwenden;
alternativ im Run-Profil beispielsweise `"steps": {"risks": "local_strata"}` ergänzen.
Ohne explizite Zuordnung gilt der bisherige Profil-Fallback. Provider und Zugangsdaten
bleiben im Run-Profil beziehungsweise in der privaten Umgebung.

`format` ist `markdown` (Default) oder `json` (ein JSON-Objekt). `required_fields` prüft erforderliche
Schlüssel eines JSON-Objekts; es ersetzt keine vollständige fachliche Validierung.
Für eigene Schemata, Chunking oder mehrstufige Algorithmen ein Python-Modul verwenden.
Prompt-Auswertungen verarbeiten ihre Eingabe in einem Modellaufruf; für große Eingaben
können kompakte Vorgängerberichte als Quelle dienen.

## Python-Auswertungen registrieren

Ein Modul exportiert eine `Evaluation` und liefert ein `EvaluationResult` zurück:

```python
from audioanalysis.core.evaluations import Evaluation, EvaluationResult


def evaluate(ctx, inputs):
    requirements = inputs["requirements"].value["requirements"]
    return EvaluationResult({"count": len(requirements)})


REQUIREMENT_COUNT = Evaluation(
    id="requirement_count",
    run=evaluate,
    depends_on=("requirements",),
    model_steps=(),  # Dieser Algorithmus benötigt selbst kein Modell.
)
```

Das Modul einmal in `application/evaluations/catalog.py` zur Registry hinzufügen.
Für eingebettete Aufrufe akzeptiert `build_evaluation_registry(extra=[REQUIREMENT_COUNT])`
zusätzliche Definitionen; `process_file` und `resume_run` nehmen diese Registry als
`evaluation_registry` entgegen. Pipeline, Resume, CLI und Archivierung benötigen
keine neue Fallunterscheidung pro Auswertungsart.

`ctx` enthält Transkript, Sprache, Kontext, Layout, Modellrouter, Settings und die
injizierten Services. `inputs` enthält die deklarierten Vorgänger als benannte
`EvaluationResult`-Objekte. Eine Auswertung soll deren Inhalte nicht verändern.
`after` definiert optionale Vorgänger: Sie werden nur dann berücksichtigt, wenn sie
mit ausgewählt wurden. So kann Tagging ein vorhandenes Ordnerergebnis verwenden,
ohne die Ordnerklassifikation zu erzwingen.

Für kontextspezifische Ausführung kann `skip_reason(ctx)` einen Überspringungsgrund
zurückgeben. `failure_policy="warning"` (Default) erlaubt unabhängige Auswertungen
weiterzulaufen; `"fail"` beendet den Lauf nach einem Fehler. Benötigte Verbraucher
laufen bei fehlgeschlagenen oder übersprungenen Vorstufen nicht mit Ersatzdaten.
Eine Modell-Auswertung deklariert ihre `model_steps`; ohne Angabe gilt ihr Schrittname.
`version` dokumentiert die Version der Auswertung im Ergebnismanifest.

## Ergebnisse, Wiederaufnahme und Lieferung

Neue Auswertungen werden automatisch unter `evaluations/ID.json` beziehungsweise
`evaluations/ID.md` gespeichert. `evaluations/index.json` dokumentiert Schritte,
Versionen, Abhängigkeiten, Status und Ergebnisdateien. Bestehende Auswertungen behalten
ihre bisherigen Dateinamen. Eigene Writer können `artifacts` zurückgeben; deren
Schlüssel müssen als `artifact_keys` deklariert sein. Zusätzliche ausgelieferte
Dateien müssen unter `evaluations/` liegen.

Resume berechnet die ausgewählten Auswertungen einschließlich ihrer benötigten
Vorstufen neu. Andere bereits vorhandene Verbraucher dieser Vorstufen werden als
`stale` markiert. Eine erneute Korrektur macht alle vorhandenen Auswertungsergebnisse
im Manifest veraltet. Der Lauf meldet dann `partial`, bis diese Verbraucher erneut
berechnet sind. Lokale Altdateien bleiben erhalten; veraltete oder fehlgeschlagene
Ergebnisse werden nicht als aktuelle Ergebnisse ausgeliefert.

Batch-ZIP und Aufnahme-ZIP enthalten das Manifest und die deklarierten erfolgreichen
Zusatzdateien. Unabhängige Ergebnisse bleiben bei einer Wiederaufnahme erhalten.
Das Ausführungsprotokoll und `meta.json` führen zusätzliche Artefakte automatisch mit.

Der bestehende optionale Termux-Cloud-Berichtsweg über `prompts/reports.json` bleibt
kompatibel. Die neue Auswertungskonfiguration gilt für die gemeinsame lokale
`run`-/Job-/Inbox-Pipeline und deren Wiederaufnahme.
