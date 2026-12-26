# USD-Szene für Isaac Sim aus `sensors_20261107_123447_0.mcap`

Statische 3D-Szene des Parkplatzes mit Kollision, Materialien, semantischen Labels und der aufgezeichneten Fahrt.
Sie wurde aus LiDAR, Kamera und INS der Aufnahme rekonstruiert.

**In Isaac Sim selbst ist sie noch nicht getestet.** Hier gab es nur einen Mac ohne NVIDIA-GPU.
Geprüft wurde sie mit den OpenUSD-Prüfregeln, dem OpenUSD-Physikparser und einem simulierten LiDAR (siehe „Genauigkeit“).

![Foto links, Szene rechts](previews/photo_vs_usd_190.jpg)

## Szene öffnen

1. Den ganzen Ordner `5_usd` (64 MB) auf den Rechner mit Isaac Sim kopieren.
2. `scene.usda` öffnen oder als Referenz in eine eigene Szene einbinden. Hat die eigene Szene schon Physik und Licht,
   dann `PhysicsScene` und `Lights` aus dieser Szene deaktivieren.
3. Mit *Play* fährt `/World/EgoRig` die aufgezeichnete Strecke ab (128,6 s).

Einheiten sind Meter, Z zeigt nach oben, X nach Osten, Y nach Norden. `z = 0` ist etwa die Bodenhöhe am Startpunkt.

**Eigenes Fahrzeug:** Die Aufnahme startet bei x = -0,56 / y = 0,09 mit Blickrichtung -162° gegen +X. `EgoRig` hat keine
Kollision und stößt nirgends an. An der engsten Stelle liegen 0,66 m zwischen der gefahrenen Linie und einem Hindernis,
bei (9, 50). Ein breites Fahrzeug passt dort nicht mittig durch.

**Kamera:** `/World/EgoRig/pylon_camera` enthält Brennweite, Bildmittelpunkt und Verzeichnung als
[OpenCV-Kameramodell](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html). Mit 1928 × 1200 Pixeln
gerendert, ist das Bild direkt mit den Rohbildern der Aufnahme vergleichbar.

**LiDAR:** Einen RTX-LiDAR unter `/World/EgoRig/rslidar` anlegen. Der Rahmen steht kopfüber, genau wie der echte Sensor.
Die [Isaac-Sim-Doku](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/sensors/isaacsim_sensors_rtx_lidar.html) nennt kein
fertiges RoboSense-Profil. Für ein eigenes: etwa 120° × 25° Sichtfeld, 10 Hz, rund 56 000 Punkte je Scan.

**Zeit:** Zeitcode 6·i gehört zu LiDAR-Scan i (60 Zeitcodes/s). Schafft die GPU keine 60 Bilder/s, läuft die Fahrt
[langsamer als in Echtzeit](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/sensors/isaacsim_sensors_multitick_rendering.html).

**Semantik:** Die Labels liegen in `UsdSemantics.LabelsAPI` (Instanz `class`). Laut
[SimReady-Doku](https://nvidia.github.io/simready-foundation/latest/guides/semantic_labels/semantic_labels.html) liest
Isaac Sim ab 6.0 dieses Format direkt. Ältere Versionen zeigen die Klassen möglicherweise nicht an.

## Inhalt

| Prim | Inhalt | Kollision |
|---|---|---|
| `/World/Ground` | 8 022 m² Boden mit Fototextur, getrennt in Pflaster/Asphalt und Gras; 73 % direkt gemessen, Lücken interpoliert | Dreiecksnetz |
| `/World/Ground/Surroundings` | grobes Umland, **extrapoliert**, keine Messung | Dreiecksnetz |
| `/World/Buildings` | 30 Fassaden, nur die gesehenen Seiten, ohne Dächer und Rückseiten | Dreiecksnetz |
| `/World/Vehicles` | 25 Autos und 1 Bus als vereinfachte Körper an gemessener Stelle | konvexe Hüllen, Bus als Quader |
| `/World/Vegetation` | 159 Bäume mit Stamm, dazu Büsche; Laub als kleine Flächen | nur Stämme |
| `/World/Furniture` | 172 Masten und Poller, 36 Mauern, 7 Schilder, 85 Blöcke, dazu nicht zugeordnete Reste | ja, außer Reste |
| `/World/EgoRig`, `/World/EgoPath` | aufgezeichnete Fahrt mit den Sensorrahmen, Weg als Linie | keine |

Attribute mit `recon:` zeigen am jeweiligen Prim, ob ein Maß gemessen oder angenommen ist.

## Genauigkeit

| Prüfung | Ergebnis |
|---|---|
| Echte LiDAR-Punkte bis 30 m, Abstand zur USD-Oberfläche | Median 1,8 cm; 97 % innerhalb von 10 cm |
| Simulierte gegen echte Strahlen bis 30 m (Toleranz 0,3 m + 2 %) | 86 % stimmen; 9 % treffen zu früh, meist auf Laub; bei 5 % fehlt Geometrie |
| Streuung der Bodenpunkte in der Karte | 1,6 cm nach dem SLAM, 39 cm nur mit INS-Posen |
| Boden bis 15 m um den Fahrweg | keine Löcher, größte Stufe auf dem Weg 0,4 cm je 10 cm |
| Kamera: Versatz zwischen Bild- und LiDAR-Kanten | Median etwa 1 px, vor der Korrektur etwa 9 px |
| OpenUSD-Prüfregeln und Physikparser | 0 Meldungen, alle 563 Kollisionskörper gültig |

## Annahmen und Grenzen

- **Reibwerte sind angenommen** (Haft-/Gleitreibung): Asphalt 0,9/0,8, Gras 0,6/0,5, alles andere 0,7/0,6.
- LiDAR-Materialien (Lack, Glas, Beton, Rinde …) sind nach Objektart vergeben, nicht gemessen.
- Bei Autos, die nur von einer Seite zu sehen waren, ist die Breite mit 1,82 m und die Länge mit 4,40 m angenommen.
- Fast kahle Bäume wirken zu dicht und halten zu viele LiDAR-Strahlen auf.
- Autos sind feste Hindernisse, keine beweglichen Körper. Was sich in der Aufnahme bewegt hat, wurde entfernt.
- Die Bilder sind gut für Orientierung und LiDAR-Tests. Für kamerabasierte Wahrnehmung sind sie nicht realistisch genug.

## Auffälligkeiten am Sensoraufbau

Diese Punkte betreffen auch andere Auswertungen dieser Aufnahme. Die Korrekturen stammen nur aus dieser einen Fahrt.
Vor dem Übernehmen sollten sie mit einem Kalibriertarget bestätigt werden.

- **Kamera-LiDAR-Kalibrierung:** Die Drehung in `/tf_static` weicht um 0,74° ab, die Brennweite in `camera_info` ist rund 2 % zu groß.
  Korrigierte Werte:
  - fx 1061,17, fy 1060,66, cx 960,22, cy 588,23, D = [-0,14237, 0,06911, -0,00145, 0,00016, -0,00437]
  - `pylon_camera` → `rslidar`: Quaternion xyzw = [0,50270, 0,50308, 0,49588, -0,49831], Position unverändert
  - vollständig in `2_slam/camera_calibration.json`
- **INS-LiDAR-Kalibrierung:** Die TF-Kette weicht um 1,0° und 4 cm ab. Ein konstanter Kursfehler des INS ließe sich davon nicht unterscheiden.
- **`/novatel/oem7/odom` nicht verwenden:** An drei Stellen springt die Höhe für etwa 1 s um rund 35 cm. Außerdem mischt das Topic
  UTM-Position und Kurs gegen geografisch Nord (2,0° Unterschied). `/novatel/oem7/inspva` ist sauber.
- **`/novatel/oem7/inspva` bezieht sich auf die IMU**, nicht auf `base_link`.

## Neu berechnen

```bash
cd Opus5.6
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
PY="$PWD/.venv/bin/python" bash scripts/run_all.sh
```

Auf einem Mac mit 24 GB RAM dauert das etwa 20 Minuten, rund die Hälfte davon entfällt auf die Bildsegmentierung (3a).
Der erste Lauf lädt zwei Netze aus dem Internet. Unter Linux ist die Kette nicht getestet.
Eine andere Aufnahme lässt sich mit `MCAP=/pfad/aufnahme.mcap` angeben, die Topic-Namen stehen in `scripts/common.py`.
Die Schwellwerte sind bisher nur an dieser Aufnahme erprobt.

| Schritt | Skripte | Ergebnis |
|---|---|---|
| 1 Extrahieren | `1_extract.py` | `1_extracted` (1,4 GB) |
| 2 SLAM und Kamerakalibrierung | `2_slam.py`, `2b_camera_calib.py` | `2_slam` |
| 3 Segmentieren und Bereinigen | `3a_segment.py`, `3b_clean.py` | `3_clean` (621 MB) |
| 4 Geometrie | `4a_ground.py`, `4b_buildings.py`, `4c_objects.py` | `4_geometry` |
| 5 USD | `5_usd.py` | `5_usd` |
| Prüfung und Vorschau | `6_check.py`, `7_preview.py` | `previews` |

Für Isaac Sim wird nur `5_usd` gebraucht. `1_extracted` und `3_clean` sind Zwischenergebnisse und lassen sich neu erzeugen.

**Datenschutz:** In `1_extracted/images` sind Kennzeichen automatisch verpixelt, aber nur stichprobenartig kontrolliert.
Personen sind nicht unkenntlich gemacht. Vor einer Weitergabe der Bilder bitte prüfen.
