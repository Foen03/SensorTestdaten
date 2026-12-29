# MCAP-Aufnahme lokal in eine USD-Szene für Isaac Sim umwandeln

Die Pipeline läuft auf dem Mac ohne Claude, Codex oder API-Schlüssel. Sie verwendet vortrainierte Modelle für die Bilderkennung. Beim ersten vollständigen Lauf kann sie Modellgewichte aus dem Internet laden.

## Vorhandene Aufnahme vollständig verarbeiten

Auf diesem Mac ist die Python-Umgebung bereits eingerichtet. Den folgenden Block ins Terminal kopieren und das Fenster bis zum Abschluss geöffnet lassen. `caffeinate -i` verhindert während des Laufs den automatischen Ruhezustand bei Inaktivität.

```bash
cd ~/TUM/WS26/AuTruck/SensorTestdaten/Astra &&
caffeinate -i bash scripts/run_all.sh "../sensors_20261107_123447_0.mcap" &&
open runs
```

Jeder vollständige Lauf legt einen eigenen Ordner unter `Astra/runs/` an. Das Terminal zeigt den Pfad zu Beginn mit `Output:` und nach erfolgreichem Abschluss mit `USD folder:` an. Der Finder öffnet sich nur bei Erfolg.

## Neue Aufnahme verarbeiten

Die MCAP-Datei in `SensorTestdaten` ablegen und im folgenden Block den Beispieldateinamen ersetzen. Für eine Datei an einem anderen Ort kannst du stattdessen den absoluten Pfad in Anführungszeichen einsetzen.

```bash
cd ~/TUM/WS26/AuTruck/SensorTestdaten/Astra &&
caffeinate -i bash scripts/run_all.sh "../meine_neue_aufnahme.mcap" &&
open runs
```

Für eine Aufnahme ähnlicher Größe sind 20–30 Minuten eine grobe Schätzung. Der vollständige Ablauf mit einer zweiten Aufnahme wurde noch nicht getestet. Vorausgesetzt werden derselbe Sensoraufbau, dieselben ROS-Topics und eine vergleichbare Außenszene.

## Nur Mesh und USD neu erzeugen

Wenn die Zwischenstände der ursprünglichen Fahrt in `Astra` vorhanden sind, kannst du Extraktion, SLAM und Segmentierung überspringen. Dieser Ablauf wurde auf dem Mac getestet.

**Achtung:** Dieser Befehl ersetzt die erzeugten USD-Dateien, Vorschauen, Prüfberichte und das ZIP im gewählten Ordner. Eigene Änderungen vorher separat sichern.

```bash
cd ~/TUM/WS26/AuTruck/SensorTestdaten/Astra &&
caffeinate -i bash scripts/run_all.sh --mesh . &&
open 5_usd
```

Der Punkt steht für den aktuellen Ordner `Astra`. Für einen späteren Lauf stattdessen dessen Ordner angeben, beispielsweise `--mesh "runs/NAME"`. Die Ergebnisse liegen dann unter `runs/NAME/5_usd/`.

## Ergebnis in Isaac Sim öffnen

Im Ergebnisordner findest du folgende Dateien.

| Datei | Verwendung |
|---|---|
| `Astra-Isaac.zip` | Auf den Isaac-Sim-Rechner kopieren und vollständig entpacken |
| `5_usd/drive.usda` | Eigenes Fahrzeug einsetzen, sofern die Pipeline eine freie Testgerade gefunden hat |
| `5_usd/scene.usda` | Umgebung mit der aufgezeichneten Sensorfahrt öffnen |
| `previews/` | Kamerabilder mit der Rekonstruktion vergleichen |
| `reports/validation.txt` | USD- und Physikprüfungen einsehen |

Die Unterordner `layers/` und `textures/` müssen neben den USD-Dateien bleiben. Die automatische Prüfung ersetzt keinen Fahrtest in Isaac Sim.

## Falls die Python-Umgebung fehlt

Nach einem frischen Git-Klon im Ordner `Astra` mit installiertem `uv` einmalig ausführen. Anschließend den vollständigen Lauf starten, da die großen Zwischenstände nicht in Git liegen.

```bash
uv venv -p 3.12 .venv &&
uv pip install -p .venv/bin/python -r requirements.txt
```

Bei einem Abbruch die letzte Fehlermeldung im Terminal und die Protokolle unter `reports/` prüfen. Details zu Sensorformaten, Kalibrierung und Fahrzeugmaßen stehen in der [Astra-README](Astra/README.md).
