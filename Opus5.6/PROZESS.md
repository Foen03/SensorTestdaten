# MCAP → USD: Prozess und Probleme

Kurzfassung für die Aufnahme `sensors_20261107_123447_0.mcap` (129 s, 208 m Fahrt). Bedienung und Messwerte stehen in der [README](README.md).

## Prozess

1. **Extrahieren:** 1 287 LiDAR-Scans, INS-Daten und 513 Bilder auslesen. Bilder entzerren, Kennzeichen verpixeln.
2. **SLAM:** Scans mit INS-Posen entzerren, zu 1-s-Teilkarten bündeln, mit GICP (small_gicp) abgleichen und als Posen-Graph mit Schleifenschlüssen (GTSAM) optimieren.
   - Lage und Zeitversatz zwischen LiDAR und INS werden mitgeschätzt.
   - Danach Kamera und LiDAR anhand von Tiefen- und Helligkeitskanten nachkalibrieren.
3. **Bereinigen:** Bilder mit OneFormer segmentieren, Klassen und Farben in eine 5-cm-Voxelkarte übertragen, bewegte Objekte und Spiegelungen entfernen.
4. **Geometrie:** Bodenmodell mit Fototextur, Fassaden als Ebenen, vereinfachte Autos, Bäume, Masten und Mauern an gemessener Stelle.
5. **USD:** Geometrie, Materialien, Kollision, Labels, Kameramodell und Fahrt in `scene.usda` schreiben.
6. **Prüfen:** OpenUSD-Prüfregeln, Befahrbarkeit, simulierte gegen echte LiDAR-Strahlen, Foto gegen Rendering.

## Probleme in den Sensordaten

- **Kamera und LiDAR etwa 9 px versetzt:** Drehung um 0,74° und Brennweite um rund 2 % falsch. Dadurch landeten Farben und Klassen auf falschen Objekten. → Schritt 2b ergänzt, jetzt etwa 1 px.
- **`/novatel/oem7/odom` springt** dreimal um rund 35 cm in der Höhe. → `/inspva` verwendet.
- **`/inspva` bezieht sich auf die IMU**, nicht auf `base_link`. → Bezugspunkt umgestellt.
- **INS allein zu ungenau:** Bodenpunkte streuen um 39 cm. → SLAM, danach 1,6 cm.
- **LiDAR-Strahl weitet dünne Objekte auf:** Masten und Stämme wirkten rund 13 cm zu dick. → Durchmesser aus Fotos gemessen oder korrigiert.

## Probleme bei der Rekonstruktion

- **Spiegelungen** erzeugten Phantomobjekte, teils auf dem Fahrweg. → Durchsichttest und freier Fahrschlauch.
- **Baumreihen als Fassaden erkannt, falsche Autos.** → strengere Regeln, abgestimmt auf diese Szene.
- **Bäume zu dicht:** 5 % der Strahlen bis 30 m treffen Laub, wo die Sicht frei war. Ungelöst.
- **Rückseiten und Dächer fehlen**, weil sie nie zu sehen waren. Mit dieser Fahrt nicht lösbar.

## Probleme bei USD und Isaac Sim

- **Nicht quadratische Pixel** unterstützt Omniverse nicht. → natives OpenCV-Kameramodell.
- **Zeittakt von 10/s** hätte die Fahrt ruckeln lassen. → 60 Zeitcodes/s.
- **In Isaac Sim noch nicht getestet**, da hier keine NVIDIA-GPU vorhanden ist.

## Was an dieser Aufnahme hängt

- Topic-Namen und das Punktformat des LiDAR in `common.py`
- Bildgröße 1928 × 1200 in drei Skripten
- Halbe Scandauer (0,043 s) in sechs Skripten
- Schwellwerte für Fassaden, Autos und Bäume, nur an diesem Parkplatz erprobt
- NovAtel-INS als Startwert für das SLAM
