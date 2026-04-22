# PhotoCollage 🖼

Desktopová aplikácia na náhodné zobrazovanie koláže fotografií z lokálneho adresára.

---

## Požiadavky

- Python 3.10+
- pygame 2.5+
- numpy 1.26+
- opencv-python 4.10+

```bash
pip install -r requirements.txt
```

---

## Spustenie

### Základné (interaktívny vstup)
```bash
python collage.py
```
Program sa opýta na adresár s fotkami.

### S parametrami
```bash
python collage.py --dir C:\Fotky\Dovolenka --cols 4 --rows 1
python collage.py -d ./photos -c 6 -r 2 --fullscreen
```

### Všetky prepínače
| Prepínač            | Skratka | Predvolené | Popis                          |
|---------------------|---------|------------|--------------------------------|
| `--dir PATH`        | `-d`    | –          | Adresár s fotkami (povinné)    |
| `--cols N`          | `-c`    | `4`        | Počet stĺpcov                  |
| `--rows N`          | `-r`    | `1`        | Počet riadkov                  |
| `--width PX`        | `-W`    | `1280`     | Šírka okna                     |
| `--height PX`       | `-H`    | `720`      | Výška okna                     |
| `--gap PX`          | `-g`    | `6`        | Medzera medzi dlaždicami       |
| `--fullscreen`      | `-f`    | vypnuté    | Celá obrazovka                 |

---

## Ovládanie

| Vstup                | Akcia                                 |
|----------------------|---------------------------------------|
| `LMB + drag`         | Posun orezu fotky v rámci dlaždice    |
| `RMB`                | Otočí dlaždicu o 90° vpravo           |
| `Wheel`              | Zoom fotky pod kurzorom               |
| `Klik na ●`          | Presun fotky do `favs` (už sa neroluje) |
| `SPACE`              | Presun aktuálnych fotiek do `flaws` + nový výber |
| `G`                  | Zap/Vyp auto-reroll (každých 10 s)    |
| `R`                  | Cykluje predvolené rozloženia         |
| `F`                  | Prepína celú obrazovku / okno         |
| `Režim -> Duplicate sorting` | Spustí porovnávanie podobných fotiek |
| `ESC`                | Ukončí aplikáciu                      |

V režime **Duplicate sorting**:
- zobrazí sa skupina podobných fotiek v layoute `5xN` so scrollom,
- `LMB` na dlaždicu vyberie víťaza,
- víťaz sa presunie do `sorted`, ostatné fotky zo skupiny do `flaws`.

---

## Predvolené rozloženia (klávesa R)
`3×1` → `4×1` → `5×1` → `6×2`

---

## Podporované formáty
`.jpg` `.jpeg` `.png` `.gif` `.bmp` `.webp` `.tiff` `.tif`

> **GIF**: zobrazí sa len prvý frame. Animácia nie je zatiaľ podporovaná.

---

## Zostavenie .exe (Windows)

```bash
build_exe.bat
```

Alebo manuálne:
```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name PhotoCollage collage.py
```

Výsledok: `dist\PhotoCollage.exe`

---

## Plánované funkcie (roadmap)

- [ ] Bez opakovania dlaždíc (`--no-repeat`)
- [ ] Adaptívne rozloženie podľa pomeru strán fotiek
- [ ] Animovaný prechod pri reroll (cross-fade)
- [ ] Konfigurácia cez `.ini` / `.json` súbor
- [ ] Webová verzia s načítaním z Instagram profilu

---

## Štruktúra kódu

```
collage.py
├── collect_images()      – rekurzívne zbieranie ciest k fotkám
├── scale_cover()         – scale + center-crop (object-fit: cover)
├── TileLoader            – asynchrónne načítanie obrázkov (threading)
└── CollageApp
    ├── _reroll()         – nový náhodný výber
    ├── _draw()           – vykresľovanie + fade-in efekt
    ├── _next_layout()    – cykluje presety
    └── run()             – hlavná slučka (60 FPS)
```
