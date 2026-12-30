# Technischer Aufbau

[Bedienung und Installation](README.md) · [Ablaufskript](scripts/run_all.sh) · [Pfade und Koordinaten](scripts/common.py)

## Eingabeprofil

Die Eingabe ist eine indexierte ROS-2-MCAP mit CDR-Nachrichten und Statistik. Die Vorprüfung kontrolliert die folgenden Topics und prüft das Format anhand von Stichproben.

| Topic | Erwarteter Inhalt |
| --- | --- |
| `/rslidar_points` | PointCloud2, Little Endian, 26 Byte je Punkt ohne Zeilenpadding |
| `/my_camera/pylon_ros2_camera_node/image_raw` | Bayer RGGB8, 1928 × 1200 Pixel |
| `/my_camera/pylon_ros2_camera_node/camera_info` | Kameramatrix und Verzerrungsparameter für dieselbe Auflösung |
| `/novatel/oem7/inspva` | Position, Orientierung, Geschwindigkeit und Status |
| `/novatel/oem7/inspvax` | Standardabweichungen für die Gewichtung im Posegraphen |
| `/tf_static` | Direkte Transformationen von base_link über imu_link und pylon_camera nach rslidar |

Die LiDAR-Felder x, y, z und intensity sind Float32 an den Bytepositionen 0, 4, 8 und 12. Danach folgen ring als UInt16 bei 16 und timestamp als Float64 bei 18. Bei einem anderen Layout müssen `POINT` in `common.py`, die Prüfung in `preflight.py` und die Extraktion zusammenpassen.

Die Zeitbasis setzt synchronisierte Sensoren, 10 Hz LiDAR und etwa 20 Hz Kamera voraus. Als Scanreferenz dient der Scanbeginn plus 43 ms. Pro Scan vergehen sechs USD-Zeitcodes bei 60 Zeitcodes pro Sekunde. Die Vorprüfung garantiert weder Synchronität noch ausreichende Messqualität.

## Datenfluss

`scripts/run_all.sh` bestimmt das Projektverzeichnis aus seinem eigenen Pfad. Es übergibt die Aufnahme als `MCAP` und den absoluten Laufordner als `PIPELINE_OUT` an die Python-Prozesse. Alle folgenden Pfade beziehen sich auf diesen Laufordner. Die Protokolle ab SLAM liegen in `reports/`.

### 1 · Rohdaten dekodieren

`preflight.py` speichert Dateiname, SHA-256, Topic-Zähler und Format in `reports/input.json`. `1_extract.py` liest Zeitabschnitte parallel und schreibt die Scans nach `1_extracted/`. Ein Index adressiert die Punkte in speicherabgebildeten NumPy-Dateien. Der Bilddurchlauf wählt jedes fünfte Bild, entzerrt es und verpixelt erkannte Kennzeichen.

Die erste INS-Position definiert den Ursprung des lokalen ENU-Systems mit X nach Osten, Y nach Norden und Z nach oben. Strecken sind in Metern angegeben. Im Code bildet `T_a_b` Punkte aus System b nach a ab.

### 2 · Bewegung und Kalibrierung schätzen

`2_slam.py` kompensiert die Bewegung innerhalb jedes Scans anhand der INS-Posen. Es bildet Teilkarten von jeweils einer Sekunde und registriert überlappende Paare mit Generalized ICP. GTSAM optimiert die Posen gemeinsam, auch bei erneut befahrenen Abschnitten. Die Zahl der Paare wächst mit der Fahrtdauer (`PAIRS_PER_SUBMAP`), und jede frühere Durchfahrt einer Stelle wird einzeln angebunden. Bleibt eine erneut befahrene Strecke länger als 10 Sekunden unverbunden, steht eine Warnung im Protokoll. Der Vergleich von INS- und LiDAR-Bewegung verfeinert Sensorlage und Zeitversatz. Das Ergebnis ist eine 50-Hz-Trajektorie in `2_slam/trajectory.npz`.

`2b_camera_calib.py` gleicht Tiefen- und Intensitätskanten mit Bildkanten ab. Die verfeinerte Transformation vom LiDAR zur Kamera und die Projektionsparameter stehen in `2_slam/camera_calibration.json`.

### 3 · Statische Karte erzeugen

`3a_segment.py` verarbeitet jedes zweite extrahierte Bild mit `shi-labs/oneformer_cityscapes_swin_large`. Die Masken in `3_clean/labels/` enthalten Objektklasse und Instanz. `3b_clean.py` projiziert Punkte in die Bilder, sammelt Farb- und Klassenbeobachtungen je Volumenzelle und prüft anhand von Sichtstrahlen und Beobachtungszeit, welche Punkte wahrscheinlich zu bewegten Objekten gehören. Die statische Karte landet in `3_clean/map.npz`, entfernte Punkte in `removed_dynamic.npz` im selben Ordner.

### 4 · Oberflächen rekonstruieren

- `4a_ground.py` erzeugt ein Bodennetz im 25-cm-Raster und eine Orthofoto-Textur aus Kamerabildern.
- `4b_buildings.py` passt vertikale Ebenen an Gebäudepunkte an und nutzt die Bildgrenze zum Himmel für die Fassadenhöhe.
- `4c_objects.py` gruppiert unter anderem Fahrzeuge, Bäume und Masten. Parameter und Geometrie stehen in `4_geometry/objects.json` und `objects.npz`. `views.py` liefert die Bildprojektion.
- `4d_visibility.py` korrigiert die Größe der Blattflächen anhand gemessener Treffer und freier Sichtlinien. Hier setzt `--mesh` wieder ein.
- `4e_cars.py` formt jedes Auto aus den LiDAR-Rohpunkten und belegt es mit Fotos. Ergebnis sind `4_geometry/cars.json` (Lage, Maße, Räder, Kennwerte), `cars.npz` (Netze) und `textures/auto_XX.jpg`.

#### Autos im Einzelnen

1. Rohpunkte ab 3 m Entfernung sammeln, dazu die Strahlen, die am Auto vorbeigehen. Näher misst der LiDAR rund 10 cm zu weit.
2. `car_shape.py` leitet Höhe und Dachlinie aus dem oberen Rand der Punkte ab, denn der LiDAR sitzt tiefer als die Dächer und sieht nur deren Kanten. Daraus entsteht ein einfaches Auto als Vorgabe für alles Ungesehene.
3. Die Messungen korrigieren diese Vorgabe in einem Distanzfeld mit 2 cm Gitterweite. Freie Strahlen schneiden weg, was über den Umriss hinausragt. Eine Symmetrieebene legt Breite und Richtung fest, und die besser gemessene Seite ergänzt die andere. Wo nur einzelne Punkte liegen, wird geglättet.
4. `car_wheels.py` sucht die Räder als Kreise in entzerrten Fotos und als Vertiefung im LiDAR-Tiefenbild. Das zweite Rad einer Seite wird als gedrehte Kopie des ersten gesucht. War die Front nie zu sehen, folgt die Länge aus der Vorderachse und dem sichtbaren Teil der Seite.
5. Scheiben sind dort, wo Laserstrahlen durch das Auto hindurchgehen. Ohne Messung ergeben sie sich aus der Dachlinie.
6. `car_photo.py` mischt aus höchstens acht Fotos je Auto eine Textur. Fotos zählen bis 23 m Entfernung, ersatzweise bis 38 m. Ungesehene Flächen übernehmen das gespiegelte Foto oder laufen in die Lackfarbe aus. Räder ohne brauchbares Foto bekommen eine einfache Felge.

Autos mit weniger als 2000 Messpunkten behalten das einfache Modell. Jeder 25. Scan bleibt bei der Formgebung außen vor, damit `6_check.py` mit unbenutzten Messungen vergleicht. Für die Kollision bekommt jedes Auto zwei konvexe Hüllen, die das sichtbare Netz unten und oben umschließen, und vier Reifen. Außenspiegel zählen nicht.

### 5 · Szene und Fahrkorridor aufbauen

`5_usd.py` schreibt die Szene mit relativen Verweisen auf Layer und Texturen in `5_usd/`. `5b_details.py` ergänzt kleine, mehrfach gemessene Oberflächen, außer an gemessenen Autos. `5c_drive.py` sucht auf beobachtetem Boden eine freie Gerade für den rechteckigen Fahrzeugumriss mit 35 cm Puffer und mindestens 4 m Fahrweg. Die Prüfung ist geometrisch. Lenkung und Fahrdynamik werden dabei nicht simuliert.

### 6 und 7 · Prüfen und ausliefern

`validate.py` prüft unter anderem die Referenzen, Meter als Einheit, Z als Hochachse und die Physikobjekte. `6_check.py` vergleicht die rekonstruierte Oberfläche mit LiDAR-Strahlen und untersucht Boden und Kameraprojektion. Ein technisch gültiges USD kann dennoch geometrische Fehler enthalten. Dafür die Messwerte in `reports/quality.txt` zusammen mit den Bildpaaren aus `7_preview.py` betrachten.

`package.py` bündelt die USD-Dateien, Texturen und gegebenenfalls die Fahrkorridordaten. Es entpackt das Archiv in einen temporären Ordner und führt dort die Validierung erneut aus. So fallen fehlende relative Verweise vor der Weitergabe auf.

## Grenzen der Rekonstruktion

Die Klassen und Objektmodelle sind auf Straßenszenen ausgelegt. Sehr kurze Fahrten, fehlendes GNSS, Hallen oder übereinanderliegende Ebenen können zu unvollständiger Geometrie führen. Verdeckte Flächen und geschätzte Fahrzeugmaße sollten bei der Auswertung gesondert geprüft werden. In der USD stehen an jedem Auto unter `recon:` der gemessene und der gespiegelte Anteil seiner Fläche, der Rest ist Modell. `length_from` und `width_from` nennen die Herkunft der Maße: `measured` (gemessen), `symmetry` (aus der Symmetrieebene), `estimated` (aus Rädern und sichtbarer Seite) oder `assumed` (üblicher Wert).
