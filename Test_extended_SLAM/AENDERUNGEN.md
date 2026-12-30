# Änderungen gegenüber `Pipeline/`

Dieser Ordner ist eine vollständige Kopie von `Pipeline/` mit zwei Erweiterungen:

1. Das SLAM verbindet erneut befahrene Stellen auch bei langen Fahrten.
2. Autos werden aus den LiDAR-Rohpunkten geformt und mit Fotos belegt.

Aufruf, Eingabe und Ausgabeordner sind gleich geblieben. Zusätzliche Python-Pakete sind nicht nötig.

## SLAM

Das SLAM vergleicht Kartenstücke von je einer Sekunde miteinander. Bisher war nach 900 Vergleichen Schluss, und zeitliche Nachbarn kamen zuerst. Ab etwa fünf Minuten Fahrt blieb deshalb kein Vergleich mehr für Stellen übrig, an denen das Auto schon einmal war.

Jetzt wächst die Zahl der Vergleiche mit der Fahrtdauer, und jede frühere Durchfahrt einer Stelle wird einzeln angebunden. Bleibt eine erneut befahrene Strecke länger als 10 Sekunden unverbunden, steht eine Warnung in `reports/2_slam.txt`.

| Versuch | Vorher | Jetzt |
| --- | --- | --- |
| Echte Aufnahme, 129 s | – | gleiche Fahrspur wie vorher, Unterschied im Median 0,6 cm, höchstens 4,1 cm |
| Nachgestellt: gleiche Strecke dreimal, 386 s | Runden liegen im Median 48 cm auseinander | 0,6 cm |
| Nachgestellt: hin und zurück, 257 s | Rückweg liegt im Median 13 cm neben dem Hinweg | 1,8 cm |

Für die nachgestellten Fahrten wurden die INS-Posen verfälscht. Ohne SLAM liegen die Durchfahrten dort im Median 53 bis 64 cm auseinander. Die dreifache Fahrt nutzt die echten Scans mit jeweils anderen Punkten. Bei Hin- und Rückfahrt sind die Scans in der fertigen USD-Szene simuliert. Eine echte Aufnahme dieser Länge wurde noch nicht verarbeitet.

## Autos

Bisher wurden Autos aus einer auf 5 cm vergröberten Karte als einfache Grundform gebaut. Der neue Schritt `4e_cars.py` nutzt alle Rohpunkte. [Aufbau.md](Aufbau.md#autos-im-einzelnen) beschreibt das Verfahren.

| Messung | Vorher | Jetzt |
| --- | --- | --- |
| LiDAR-Treffer näher als 5 cm an der Oberfläche | 51 % | 70 % |
| LiDAR-Treffer näher als 10 cm an der Oberfläche | 71 % | 86 % |
| Strahl trifft das Auto, im Modell fehlt dort Geometrie | 11,7 % | 3,6 % |
| Strahl geht am Auto vorbei, das Modell versperrt ihn | 1,8 % | 1,3 % |
| Fehler der Länge | 53 cm | 5 cm |
| Fehler der Breite | 8 cm | 6 cm |
| Fehler der Höhe | 8 cm | 1 cm |
| Dreiecke je Auto | 1.800 | 13.300 |

Die ersten vier Zeilen vergleichen 17 Autos mit jedem 25. Scan. Diese Scans werden bei der Formgebung nicht benutzt. Treffer auf Scheiben zählen nicht, weil der Laser dort meist hindurchgeht. Alle 17 Autos sind genauer geworden. Die Maße sind mittlere Abweichungen von den Herstellerangaben bei acht Autos, deren Modell auf den Fotos erkennbar ist. Fünf davon dienten auch zum Einstellen der Längenregel, bei fremden Autos ist deshalb etwas mehr Fehler zu erwarten.

Die übrige Szene ist gleich gut geblieben. Bis 30 m Entfernung stimmen 91,4 % der LiDAR-Strahlen mit dem Modell überein, vorher waren es 91,3 %.

Für die Physik bleibt es bei zwei konvexen Hüllen und vier Reifen je Auto.

## Geänderte Dateien

| Datei | Änderung |
| --- | --- |
| `scripts/2_slam.py` | Auswahl der Vergleiche, Prüfung der Verbindungen, weniger Speicher |
| `scripts/4e_cars.py` | neu: Autos formen und texturieren |
| `scripts/car_shape.py`, `car_wheels.py`, `car_photo.py` | neu: Form, Räder und Texturen für `4e_cars.py` |
| `scripts/5_usd.py` | liest die Autos aus Schritt 4e |
| `scripts/5b_details.py` | setzt keine Einzelflächen mehr vor gemessene Autos |
| `scripts/7_preview.py` | neue Übersicht `previews/cars.jpg` |
| `scripts/run_all.sh` | ruft Schritt 4e auf |
| `scripts/refine.py` | entfernt, durch `4e_cars.py` ersetzt |
| `README.md`, `Aufbau.md` | neue Schritte und Ausgaben |

## Bekannte Grenzen

- **Ungesehene Seiten:** Was weder LiDAR noch Kamera erfasst haben, wird gespiegelt oder ist glatte Grundform in Lackfarbe. In der Testfahrt betrifft das vor allem die Fronten.
- **Länge ohne sichtbare Front:** Sie wird aus der Seitenansicht geschätzt. Die Regel ist an fünf Autos dieser einen Aufnahme eingestellt, also an wenigen Beispielen. An solchen Autos steht in der USD `recon:length_from = estimated`.
- **Breite:** Autos geraten bis zu 13 cm zu schmal. Der LiDAR misst nach einer Prüfung an Pollern rund 3 bis 4 cm zu weit. Das ist nicht korrigiert.
- **Schwarzer Lack:** Er wirft wenig Laserlicht zurück. Solche Flächen bleiben leicht wellig.
- **Wenige Messpunkte:** Autos mit weniger als 2000 Punkten behalten die einfache Grundform.
- **Lange Fahrten:** Das SLAM braucht überschlägig knapp 1 GB Arbeitsspeicher je Fahrtminute. Der nächste Engpass ist `3b_clean.py` mit 16 GB in der Spitze für zwei Minuten, bei längeren Fahrten mehr.
- **Mehrere Aufnahmen:** Ein Lauf verarbeitet weiterhin genau eine MCAP-Datei.

## In `Pipeline/` übernehmen

`scripts/`, `README.md` und `Aufbau.md` aus diesem Ordner kopieren und `scripts/refine.py` löschen. Bereits gerechnete Läufe lassen sich mit `bash scripts/run_all.sh --mesh <Laufordner>` auf die neuen Autos umstellen, ohne SLAM und Segmentierung zu wiederholen.
