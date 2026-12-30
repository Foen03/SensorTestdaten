# Von ROS 2 zu OpenUSD

Die Pipeline rekonstruiert aus einer Fahrt eine statische 3D-Umgebung mit Texturen, Kollisionsgeometrie und animierter Sensortrajektorie. Sie ist für Außenaufnahmen mit RoboSense-LiDAR, Pylon-Kamera und NovAtel-Navigation ausgelegt. Die [technische Beschreibung](Aufbau.md) nennt alle erforderlichen Topics, Datenformate und Verarbeitungsschritte.

## Lokal einrichten

Öffne ein Terminal im geklonten Repository. Du brauchst Bash, Python 3.12 und eine passende, separat bereitgestellte MCAP-Datei. ROS 2 und Isaac Sim werden für die Rekonstruktion nicht benötigt. Die Paketversionen wurden auf macOS mit Apple Silicon verwendet. Auf Linux oder Windows mit WSL hängt die Installation von der Verfügbarkeit der nativen Pakete ab.

Mit `uv` die lokale Umgebung erstellen und die Abhängigkeiten installieren.

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
```

Alternativ mit vorhandenem Python 3.12 und pip installieren.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Beim ersten vollständigen Lauf benötigen der Kennzeichendetektor und OneFormer Internetzugriff für die Modellgewichte. Die Segmentierung verwendet je nach Verfügbarkeit MPS, CUDA oder die CPU. Plane zusätzlich zur Aufnahme und den Modellen mehrere GB freien Speicher ein. Eine etwa zweiminütige Testfahrt erzeugte rund 2,2 GB Ergebnisse.

## Fahrt verarbeiten

Ersetze den Beispielpfad durch deine Datei. Sie kann außerhalb des Repos liegen. Alternativ kannst du sie lokal unter `data/` ablegen.

```bash
fahrt="/Pfad zur Aufnahme/fahrt.mcap"
bash scripts/run_all.sh --check "$fahrt"
```

Die optionale Vorprüfung liest den Index und einzelne Nachrichten, prüft das Sensorformat und berechnet die Prüfsumme über die gesamte Datei. Bei Erfolg findest du im ausgegebenen Ordner `reports/input.json`. Starte anschließend den vollständigen Lauf.

```bash
bash scripts/run_all.sh "$fahrt"
```

Jeder Aufruf mit einer Aufnahme erzeugt einen eigenen Ordner `runs/<Dateiname>.<Zufallscode>/`. Die erste Ausgabezeile zeigt den Pfad. Der vollständige Lauf wiederholt die Vorprüfung. Ein Fehler stoppt die Verarbeitung. Bereits berechnete Dateien bleiben erhalten.

## Ergebnis verwenden

| Datei im Laufordner | Verwendung |
| --- | --- |
| `previews/overview.jpg` | Überblick, sofern ein Fahrkorridor gefunden wurde |
| `previews/photo_vs_usd_*.jpg` | Links Kamerabild, rechts gerenderte Szene für ausgewählte Bildnummern |
| `previews/cars.jpg` | Bis zu zwölf Autos aus der Nähe, oben Foto, unten USD |
| `reports/2_slam.txt` | Bahnschätzung. Warnt, wenn erneut befahrene Stellen nicht verbunden wurden |
| `reports/cars.txt` | Je Auto Messpunkte, Maße, Radstand und Anteil der gemessenen Fläche |
| `reports/quality.txt` | Boden, Kameraprojektion und Vergleich mit LiDAR-Messungen |
| `reports/validation.txt` | Technische Prüfung der USD-Dateien |
| `scene.zip` | Entpacken und den gesamten Ordner `5_usd/` zusammenhalten |

Öffne in Isaac Sim **`5_usd/scene.usda`** und starte die Wiedergabe, um die Aufnahmefahrt mit dem animierten Sensorträger zu betrachten. Für ein eigenes Fahrzeug öffne **`5_usd/drive.usda`**. Diese Variante deaktiviert die Aufnahmefahrt. Start und Ziel stehen in `reports/drive.json`. Fahrzeug und Controller musst du selbst hinzufügen. Findet die Pipeline keine passende Gerade, bleibt die Basisszene verfügbar.

**Vor einer Weitergabe** Fotos, Texturen, Standortdaten und Berichte prüfen. Die automatische Verpixelung kann Kennzeichen übersehen. Personen können erkennbar bleiben. Git ignoriert lokale Aufnahmen, Ergebnisse, Caches und die Python-Umgebung.

## Erneut bauen und Fehler eingrenzen

- **Wenig Arbeitsspeicher** – Mit `WORKERS=2 bash scripts/run_all.sh "$fahrt"` die parallele Verarbeitung reduzieren.
- **Formatfehler** – Die Fehlermeldung mit dem [Eingabeprofil](Aufbau.md#eingabeprofil) vergleichen. Bei abweichenden Sensordaten müssen auch die Decoder und Kalibrierannahmen passen.
- **Anderer Python-Interpreter** – Mit `PY=/absoluter/pfad/bin/python bash scripts/run_all.sh "$fahrt"` eine vorhandene Umgebung verwenden.
- **Fehler ab Schritt 4d oder neue Fahrzeugabmessungen** – Wenn die Schritte bis 4c erfolgreich waren, den vollständigen Laufordner angeben. Der folgende Aufruf überschreibt die späteren Ergebnisse. Eigene Änderungen vorher sichern.

```bash
run="runs/fahrt.ABC123"  # durch den tatsächlichen Laufordner ersetzen
VEHICLE_WIDTH=1.6 VEHICLE_LENGTH=4.5 bash scripts/run_all.sh --mesh "$run"
```

Die Maße gelten in Metern einschließlich Anbauten und Last. Standard sind 1,4 m Breite und 4,0 m Länge. Für den Neuaufbau müssen die Zwischenstände und `reports/input.json` erhalten bleiben. Das ZIP allein reicht dafür nicht.
