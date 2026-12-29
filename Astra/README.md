# Astra · Parkplatz aus ROS 2 nach OpenUSD

Ziel ist eine statische Umgebung für Fahr- und Sensortests. Die Basis ist die
mitgelieferte Opus5.6-Pipeline. Die Skripte wurden nach Astra übernommen,
damit neue Durchläufe den Vergleichsordner weder benötigen noch verändern.

## In Isaac Sim öffnen

Den ganzen Ordner [5_usd](5_usd/) kopieren oder [Astra-Isaac.zip](Astra-Isaac.zip)
entpacken. Die Unterordner für Layer und Texturen müssen zusammenbleiben.

- **Eigenes Fahrzeug** über [drive.usda](5_usd/drive.usda). Diese Stage lädt
  die statische Umgebung, deaktiviert die Aufnahmefahrt und enthält
  Start, Ziel und die Kamera `/World/TestDrive/Overview`. Kein Stapler
  oder Fahrzeugcontroller enthalten. Die Umgebung hat bereits Licht,
  Schwerkraft und eine PhysicsScene. Beim Zusammenführen mit einem
  vorhandenen Projekt doppelte PhysicsScenes und zusätzliche Bodenebenen
  vermeiden.
- **Sensorvergleich** über [scene.usda](5_usd/scene.usda). Bei Wiedergabe
  bewegt sich `/World/EgoRig` für 128,6 Sekunden entlang der Aufnahme.
  `pylon_camera` ist die Kamera, `rslidar` der Montagepunkt für einen
  separat zu konfigurierenden simulierten Sensor. Zeitcode 6 × Scanindex
  bei 60 Zeitcodes/s. Das Rig hat keine Fahrzeugphysik.

![Vorschau der USD aus der Übersichtskamera](previews/overview.jpg)

### Erster Fahrversuch

Die [Karte](reports/drive.png) zeigt in Grün eine **33,45 m lange Gerade**
für ein angenommenes Fahrzeug von 4,00 m Länge und 1,40 m Breite
einschließlich Gabeln. Die braune Linie ist die Originalfahrt. An deren
engster Stelle sind es nur ca. 66 cm von der Linie zum Hindernis.
Deshalb eignet sie sich nicht als ungeprüfter Fahrbefehl.

| Marker unter /World/TestDrive | X Ost [m] | Y Nord [m] | Z Boden [m] | Drehung um +Z |
|---|---:|---:|---:|---:|
| Start | −8,905 | 0,995 | −0,160 | 78,105° |
| Finish | −2,011 | 33,727 | 0,096 | 78,105° |

1. Den Stapler als Referenz in eine eigene Arbeitskopie laden. Die Marker
   setzen **+X als lokale Vorwärtsrichtung** voraus. Bei anderer Modellachse
   die Drehung korrigieren.
2. Die Mitte des gesamten Grundrisses auf Start ausrichten. Z ist die
   Bodenhöhe, also den Versatz des Modellursprungs zu den Reifenaufstandspunkten
   addieren. Die exakten Posen stehen in [drive.json](reports/drive.json).
3. Zuerst im Stand bei eingeschalteter Physik Radkontakt, Einsinken und
   Kollisionen prüfen. Dann langsam geradeaus fahren und bremsen.
   Die Rasterprüfung ergab 100 % als gemessen markierte Bodenzellen
   im überstrichenen Rechteck, höchstens 3,71 % lokale Steigung und
   mindestens rund 1,17 m Abstand der Prüflinie zu gesperrten Zellen.
   Wenden, Bremsweg, Last und Mastbewegung wurden nicht simuliert.

**Prüfstand** · Die nach dem Entpacken geladenen Stages bestehen je 30
OpenUSD-Regeln, alle Verweise lösen auf und der USD-Physikparser erkennt
667 gültige Kollisionsformen. [Prüfbericht](reports/package.txt).
Auf diesem Mac fand **kein Lauf in Isaac Sim oder PhysX** statt.
Das Protokoll enthält eine Plattformwarnung zur CPU-Cachezeile der USD-Bibliothek.

## Vergleich am selben Datensatz

| Messung bis 30 m | Opus 5.6 | Astra |
|---|---:|---:|
| Passende erste Treffer bei 30 cm + 2 % der Distanz | 86,4 % | **91,4 %** |
| Zu frühe Treffer | 8,7 % | 6,3 % |
| Zu spät oder kein Treffer | 4,9 % | 2,3 % |
| Strahlfehler unter 10 cm | 44,16 % | **48,73 %** |
| Median Punktabstand zur nächsten Fläche | 1,8 cm | 1,6 cm |
| Median bei nächster Fläche der Klasse Pkw | 3,6 cm | 2,3 cm |

[Opus-Messung](reports/opus.txt) und [Astra-Messung](reports/astra.txt)
nutzen dieselben 52 Scans und 327.302 Strahlen bis 30 m. Ein Strahl
muss die erste Fläche in passender Entfernung treffen. Beim Punktabstand
genügt irgendeine nahe Oberfläche, auch wenn sie seitlich neben dem
Strahl liegt. Deshalb ist ein kleiner Median kein Nachweis für
zentimetergenaue Sensordistanzen. Die Stichprobe für den Punktabstand
ist kleiner, die Zuordnung zur nächsten Klasse kann sich ändern.
Die Werte messen Übereinstimmung mit der Aufnahme, keine absolute
Genauigkeit an einer unabhängig vermessenen Strecke.

Die Bodenprüfung fand im Raster mit 539.875 Proben keine Löcher und
auf der aufgenommenen Linie maximal 4 mm Höhenänderung pro 10 cm.
Das geglättete 25-cm-Höhenraster kann flache Bordsteine verschleifen.
Das äußere Gelände ist extrapoliert. Die Haft-/Gleitwerte für befestigte
Flächen (0,9/0,8), Gras (0,6/0,5) und feste Objekte (0,7/0,6) sind
Annahmen. Geparkte Fahrzeuge sind statisch. Baumkronen, Restflächen
und unklassifizierte Details wirken nicht als feste Hindernisse.

**Links Kamera, rechts USD** · [weitere Ansichten](previews/)

![Vergleich aus derselben Kamerapose](previews/photo_vs_usd_190.jpg)

## Herkunft der Daten und Arbeitsschritte

1. **Extraktion.** Für diesen Lauf habe ich aus `sensors_20261107_123447_0.mcap`
   die RoboSense-Punkte, Zeitversätze, Intensitäten, INS/IMU, TF und
   Kameraparameter neu extrahiert. 1.287 Scans, 72,3 Mio. Punkte. Alle
   Dateien dieser Stufe außer Bildern und Bildliste wurden byteweise mit
   dem Opus-Stand verglichen. Bilder, Bildliste und die Stufen 2 bis 4c
   stammen hier aus dessen Cache. Das ist kein unabhängiger zweiter SLAM.
2. **Posen.** 2_slam.py kombiniert Scanregistrierung und NovAtel INSPVA.
   2b_camera_calib.py verfeinert die Projektion. Die lokale ENU-Karte
   hat eine andere Nullhöhe als die USD. Bei allen Projektionen den
   z_ref aus ground.npz genau einmal berücksichtigen.
3. **Statische Karte.** 3a segmentiert entzerrte Kamerabilder mit OneFormer.
   3b fusioniert bewegungskorrigierte Punkte und Bildklassen und verwirft
   mutmaßlich bewegte Objekte. Fehlklassifikationen bleiben möglich.
4. **Basisgeometrie.** 4a erzeugt ein Höhenfeld mit Fototexturen.
   4b rekonstruiert sichtbare Fassaden. 4c gruppiert Fahrzeuge, Vegetation
   und weitere Hindernisse. Verdeckte Rückseiten sind teils ergänzt.
5. **Sichtlinien.** 4d wirft Strahlen aus den realen Sensorposen auf
   die Laubflächen. Bei wiederholtem Widerspruch zwischen einem frühen
   Treffer und einer weiter entfernten echten Messung schrumpft das
   betreffende Viereck. Vier Durchläufe legen dahinterliegende Schichten
   frei. Zentren, Stämme und Physikkörper bleiben dabei erhalten.
   Jeder 25. Scan bleibt bei diesem Schritt außen vor, weil er zum
   Vergleich dient. Die gemeinsame Basiskarte kennt diese Scans bereits.
6. **Fahrzeugnetze.** In `refine.py` wird die ursprüngliche Karosserie
   aus Dachlinie und Grundriss iterativ an klassifizierte LiDAR-Punkte
   angepasst. Benachbarte Knoten bewegen sich möglichst ähnlich, die
   Verschiebung pro Knoten bleibt unter oder bei 16 cm. Ohne hinreichende
   Beobachtung bleibt die ursprüngliche Schätzung. Die konvexen
   Kollisionshüllen entstehen danach. Alle 104 Reifen der 25 Pkw und
   des Busses erhalten eigene statische Kollisionszylinder. Das hilft
   bei tief liegenden Gabelzinken. Radposition und Durchmesser sind Annahmen.
7. **Fototexturen.** Für jedes Pkw-Dreieck werden Blickwinkel, Entfernung,
   Verdeckung durch andere modellierte Autos und die Bildmaske geprüft.
   Bis zu sechs komplementäre Ansichten pro Auto gehen in einen UV-Atlas.
   13 von 25 Pkw erhielten Teiltexturen, pro texturiertem Auto 14–47 %
   der gesamten Karosseriefläche einschließlich Unterseite. Der Rest
   verwendet Materialfarben. Übergänge, Spiegelungen und verdeckte Bereiche
   können verzerrt erscheinen.
8. **Restflächen.** 5b sucht Strahlen, bei denen das Netz zu weit hinten
   oder gar nicht getroffen wird. Mindestens vier Messungen in einem
   11,5-cm-Voxel, zeitliche Streuung und Nähe zur bereinigten Farbkarte
   sind nötig. Ein zweiter Strahltest verwirft widersprüchliche Kandidaten.
   Diese kleinen Vierecke in `/World/Details` sind sichtbar und haben keine
   Kollision. Sie verbessern die Tiefenwiedergabe, können aber gerade
   aus ungewohnten Blickrichtungen wie einzelne Plättchen aussehen.
   Zum Vergleich lässt sich der Layer `layers/details.usdc` stummschalten.
9. **Fahrfläche.** 5c projiziert die konvexen Umrisse der statischen
   Hindernisse über alle Höhen auf ein 5-cm-Raster. Zusätzlich sperrt es
   Gras, Flächen außerhalb des Kerngebiets, Steigungen über 7 % und
   Kartenpunkte mit mindestens zwei Beobachtungen in 0,13–3,20 m Höhe.
   Es sucht nahe der Aufnahme eine gerade Spur in 3°-Schritten. Der
   Mittelpunkt braucht halbe Breite plus 35 cm Reserve und 10 cm
   Rasterpuffer. Danach wird der gesamte überstrichene Fahrzeuggrundriss
   auf demselben Raster geprüft. Ohne passende Gerade gibt es nur die
   Sensorszene. Die Suche ist konservativ, überhängende Objekte können
   eine eigentlich nutzbare Strecke sperren.
10. **Prüfung.** validate.py prüft beide Einstiegspunkte, Abhängigkeiten,
    Physik und Startpose. 6_check.py misst an den aus der USD geladenen
    Dreiecken. 7_preview.py erzeugt CPU-Strahlbilder mit Embree an den
    Kameraposen. Das vorherige VTK-Rendering konnte hier keinen OpenGL-
    Kontext anlegen. Die Vorschau simuliert weder RTX noch Belichtung
    oder Materialreflexionen.

## Nächste Aufnahme

Mit dem gleichen Sensoraufbau und einer ähnlichen Außenszene in
`SensorTestdaten/Astra` ausführen. Die vorhandene lokale .venv reicht
hier aus. Auf einem neuen Rechner zuerst die Umgebung anlegen.

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
bash scripts/run_all.sh /absoluter/pfad/neue_fahrt.mcap
```

Jeder Rohdatenlauf erhält ein eigenes Verzeichnis unter `runs/`.
Die Pipeline erfasst SHA-256, Topic-Zahlen und Datenformat in
`reports/input.json`. Der erste vollständige Durchlauf benötigt Zugriff
auf die Gewichte von OneFormer Cityscapes und des Kennzeichendetektors.
Die Versionen sind auf macOS mit Apple Silicon ausgerichtet. Den
vollständigen Neuaufbau mit einer zweiten Aufnahme habe ich nicht getestet.

**Nur Mesh, USD, Fahrkorridor und Prüfungen neu berechnen** mit den
lokalen Zwischenständen dieser Fahrt. Der Befehl ersetzt erzeugte
Ausgabedateien, eigene Änderungen deshalb in einem separaten USD-Layer
ablegen. Statt des Punktes kann ein fertiges Laufverzeichnis stehen.

```bash
bash scripts/run_all.sh --mesh .
```

**Andere Staplerabmessungen** in Metern einschließlich Gabeln und Last.
Die Rechteckmitte muss zum gewählten Fahrzeugbezugspunkt passen.
Dieser kurze Lauf ersetzt die Fahransicht und die zugehörigen Berichte.

```bash
export MPLCONFIGDIR="$PWD/.cache"
VEHICLE_WIDTH=1.6 VEHICLE_LENGTH=4.5 .venv/bin/python scripts/5c_drive.py
.venv/bin/python scripts/validate.py
.venv/bin/python scripts/7_preview.py
.venv/bin/python scripts/package.py
```

Für ein anderes Ergebnisverzeichnis vorher `export ASTRA_OUT="$PWD/runs/NAME"`
setzen. Für diese Aufnahme anschließend `unset ASTRA_OUT` verwenden.

### Voraussetzungen und typische Fehler

- Die Vorprüfung erwartet ROS 2 mit CDR und MCAP-Index, RoboSense
  PointCloud2 mit Einzelzeitstempeln und 26 Byte je Punkt, NovAtel
  INSPVA, statische TF-Kette und Pylon Bayer RGGB8 mit 1928 × 1200.
  Die tatsächlichen Felder und Topics stehen in [input.json](reports/input.json).
  Für andere Namen zuerst `scripts/common.py` anpassen. Bei anderen
  Punktformaten müssen auch Decoder und Vorprüfung geändert werden.
- Die zeitliche Zuordnung setzt hier 10 Hz LiDAR mit Referenzzeit
  Scanbeginn +43 ms, etwa 20 Hz Kamera und synchronisierte Zeitstempel
  voraus. Diese Annahmen werden nicht vollständig automatisch geprüft.
  Andere Frequenzen erfordern u. a. eine Anpassung von CODES_PER_SCAN,
  IMAGE_EVERY und der Zeitfenster. Andere Kameras erfordern Anpassungen
  der festen Bildgrenzen in Kalibrierung, Texturierung und Projektion.
- Das Modell ist auf Straßenklassen, Fassaden, Autos und Vegetation
  ausgelegt. Hallen mit Regalen und Paletten, Etagen übereinander,
  starkes Gefälle oder fehlendes GNSS erfordern andere Segmentierung,
  Objektmodelle oder Odometrie. Sehr kurze und strukturarme Fahrten
  können bei Registrierung oder Objektgruppierung scheitern.
- Eine Fahrt dieser Größe erzeugt gut 2 GB Zwischenstände. Speicher-
  und Rechenbedarf wachsen mit Länge und Kartenausdehnung. Bei knappem
  RAM Workerzahl reduzieren, lange Aufnahmen in überlappende Abschnitte
  aufteilen und den Übergang gesondert registrieren.
- Die extrahierten Bilder enthalten automatisch verpixelte Kennzeichen.
  Personen, übersehene Kennzeichen und der geografische Ursprung können
  in Fotos, Texturen oder Metadaten verbleiben. Vor Weitergabe prüfen.

## Wo Astra 6.3 hilft

Kein Schritt im Skript benötigt Astra, einen OpenAI-Schlüssel oder ein
ChatGPT-Kontingent. Die Bildsegmentierung und Kennzeichenerkennung
verwenden eigene Modelle. Dateiformate lesen, SLAM lösen, Netze
berechnen und Prüfzahlen wiederholen die lokalen Programme.

Astra ist hilfreich, wenn die nächste Aufnahme abweicht. Beispielsweise
kann es anhand der Felder und TF-Kette einen neuen Parser erstellen,
Doppelkonturen auf Zeitversatz oder Posenfehler eingrenzen und eine
Änderung an denselben Prüfstrahlen gegen die unveränderte Szene testen.
Bei einem Fehlversuch zuerst `reports/input.json`, das letzte Stufenlog,
einen Fotovergleich und die genaue Problemstelle angeben.

## Welcher zusätzliche Input bringt am meisten?

1. **Fahrzeugdaten** mit tatsächlichen Abmessungen, Lage des USD-Pivots,
   Radaufstandspunkten, Gabelhöhe, Lenkeinschlag und Wendekreis. Damit
   kann die Prüfung Kurven, Überhänge und die Höhe der Last einbeziehen.
2. **Gegenfahrt und Querblicke**, besonders an Parkreihen, niedrigen
   Mauern, Bordsteinen und hinter Bäumen. Verdeckungen lassen sich aus
   einer einzigen Blickrichtung kaum auflösen. Für niedrige Hindernisse
   hilft ein nach unten gerichteter zusätzlicher Sensor.
3. **Kalibrierziel und gemeinsame Uhr.** Die wiederverwendete Kalibrierung
   reduzierte den medianen Kantenversatz auf zurückgehaltenen Bildern
   von 9,71/8,77 auf 0,55/1,12 Pixel in x/y. Diese Korrektur neu prüfen,
   sobald der Aufbau geändert wird.
4. **Unabhängige Kontrolle.** Eine zweite Fahrt zurückhalten und mehrere
   Festpunkte, lichte Durchfahrtsbreiten sowie Bordsteinhöhen nachmessen.
   Erst damit lässt sich die absolute Maßhaltigkeit außerhalb der
   für die Rekonstruktion genutzten Daten beurteilen.
