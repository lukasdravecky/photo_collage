"""
PhotoCollage – náhodná koláž dlaždíc z adresára s fotkami
==========================================================
Ovládanie:
  SPACE          – nový náhodný výber dlaždíc
  G              – zapnúť/vypnúť auto-reroll (každých 10 s)
  Koliesko myši  – zoom fotky pod kurzorom
  Pravé tlačidlo – otočí dlaždicu o 90° doprava
  Klik na ●      – presun fotky do /favs (vpravo hore na dlaždici)
  R              – zmeniť rozloženie (cykluje predvolené rozloženia)
  F              – prepnúť celú obrazovku
  ESC / Q        – ukončiť

Spustenie:
  python collage.py --dir /cesta/k/fotkam --cols 4 --rows 1
  python collage.py -d ./photos              (predvolene 4×1)
  python collage.py                          (pýta sa interaktívne)
"""

import pygame
import os
import sys
import random
import argparse
import threading
import queue
import shutil
import math
from pathlib import Path

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None

try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None

# ─── Konfigurácia ──────────────────────────────────────────────────────────────

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif", ".jfif"}

PRESET_LAYOUTS = [
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 2),
]

GAP          = 2          # medzera medzi dlaždicami v px
BG_COLOR     = (10, 10, 10)
HINT_COLOR   = (200, 200, 200)
HINT_BG      = (0, 0, 0, 140)
FADE_SPEED   = 18         # kroky alpha pri fade-in (0–255), ~20% rychlejsie
AUTO_REROLL_MS = 10_000   # interval auto-reroll v ms
ZOOM_STEP = 0.05          # krok zoomu na jedno koliesko
ZOOM_MIN  = 0.85
ZOOM_MAX  = 5.00
FAV_BTN_SIZE = 36
TOP_BAR_H = 34
MODE_NORMAL = "normal"
MODE_GALLERY = "gallery"
MODE_DUP_SORT = "dup_sort"
MENU_X = 10
MENU_Y = 6
MENU_W = 120
MENU_H = 22
MENU_ITEM_H = 30
DUP_COLS = 5
DUP_INFO_H = 20
DUP_SCROLL_ROW_STEP = None  # nastavuje sa podľa vysky rady v duplicate mode
# Duplicate sorting – laditeľné prahy (znížiť PHASH_PREFILTER_MAX = menej ORB párov,
# znížiť ORB_FEATURES = rýchlejší výpočet deskriptorov, no menej presný)
ORB_FEATURES         = 200   # počet keypoints na fotku (600 = presnejšie, 100 = rýchle)
PHASH_PREFILTER_MAX  = 15    # max Hamming vzdialenosť pHash (nižšie = prísnejšie, rýchlejšie)
ORB_GOOD_MATCHES_MIN = 12    # min počet dobrých zhôd (závisí od ORB_FEATURES)
ORB_DISTANCE_MAX     = 52    # max vzdialenosť jednej ORB zhody
ORB_GOOD_RATIO_MIN   = 0.22  # min podiel dobrých zhôd z celkového počtu


# ─── Pomocné funkcie ───────────────────────────────────────────────────────────

def collect_images(directory: str) -> list[str]:
    """Vráti zoznam všetkých podporovaných obrázkov v adresári (rekurzívne)."""
    paths = []
    for root, dirs, files in os.walk(directory):
        # Ignoruj podadresare favs/flaws/sorted aj ich podstrom.
        dirs[:] = [d for d in dirs if d.lower() not in {"favs", "flaws", "sorted"}]
        for f in files:
            if Path(f).suffix.lower() in SUPPORTED_EXT:
                paths.append(os.path.join(root, f))
    return paths


def _load_cv_gray(path: str):
    if cv2 is None or np is None:
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def compute_phash(path: str) -> int | None:
    gray = _load_cv_gray(path)
    if gray is None:
        return None
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:8, :8]
    med = np.median(dct_low[1:, 1:])
    bits = dct_low > med
    val = 0
    for b in bits.flatten():
        val = (val << 1) | int(bool(b))
    return val


def orb_descriptor(path: str):
    gray = _load_cv_gray(path)
    if gray is None:
        return None
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    _, desc = orb.detectAndCompute(gray, None)
    return desc


def _hamming_int(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def group_similar_images(paths: list[str], progress_cb=None) -> list[list[str]]:
    """Najde len tesne zladené rodiny obrazkov (seed clique, bez prelievania cez mosty).
    progress_cb(analyzed, total) sa volá po spracovaní každého súboru."""
    if cv2 is None or np is None:
        return []

    phashes: dict[str, int] = {}
    descs: dict[str, object] = {}
    valid_paths: list[str] = []
    total = len(paths)

    for i, p in enumerate(paths):
        h = compute_phash(p)
        if progress_cb is not None:
            progress_cb(i + 1, total)
        if h is None:
            continue
        d = orb_descriptor(p)
        if d is None or len(d) < 8:
            continue
        phashes[p] = h
        descs[p] = d
        valid_paths.append(p)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def direct_match(i: int, j: int) -> bool:
        pi = valid_paths[i]
        pj = valid_paths[j]
        if _hamming_int(phashes[pi], phashes[pj]) > PHASH_PREFILTER_MAX:
            return False

        di = descs[pi]
        dj = descs[pj]
        try:
            matches = matcher.match(di, dj)
        except Exception:
            return False

        good = [m for m in matches if m.distance <= ORB_DISTANCE_MAX]
        if len(good) < ORB_GOOD_MATCHES_MIN:
            return False

        denom = min(len(di), len(dj))
        ratio = (len(good) / denom) if denom else 0.0
        return ratio >= ORB_GOOD_RATIO_MIN

    n = len(valid_paths)
    if n < 2:
        return []

    remaining = list(range(n))
    groups: list[list[str]] = []

    def seed_score(idx: int, candidates: list[int]) -> tuple[int, int]:
        direct = 0
        for other in candidates:
            if other == idx:
                continue
            if direct_match(idx, other):
                direct += 1
        # Viac priamych zhôd je lepšie; pri zhode preferuj seed s vyššou podpou.
        return direct, -idx

    while len(remaining) >= 2:
        best_seed = remaining[0]
        best_score = seed_score(best_seed, remaining)
        for idx in remaining[1:]:
            score = seed_score(idx, remaining)
            if score > best_score:
                best_seed = idx
                best_score = score

        cluster = [best_seed]
        changed = True
        while changed:
            changed = False
            for idx in list(remaining):
                if idx in cluster:
                    continue
                if all(direct_match(idx, member) for member in cluster):
                    cluster.append(idx)
                    changed = True

        if len(cluster) > 1:
            groups.append([valid_paths[i] for i in cluster])

        used = set(cluster)
        remaining = [i for i in remaining if i not in used]

    groups.sort(key=len, reverse=True)
    return groups


def scale_cover(surface: pygame.Surface, tw: int, th: int, zoom: float = 1.0) -> tuple[pygame.Surface, int, int, int, int]:
    """Škáluje obrázok podľa šírky (bez auto-fit na výšku) a vráti výrez cez offsety."""
    sw, sh = surface.get_size()
    # Default = fit na sirku dlazdice; dalsie priblizenie riesi zoom kolieskom.
    base_scale = (tw / sw) if sw > 0 else 1.0
    scale = max(0.01, base_scale * zoom)
    nw, nh = int(sw * scale + 0.5), int(sh * scale + 0.5)
    scaled = pygame.transform.smoothscale(surface, (nw, nh))
    max_x = max(0, nw - tw)
    max_y = max(0, nh - th)
    ox = max_x // 2
    oy = max_y // 2
    return scaled, ox, oy, max_x, max_y


def make_placeholder(tw: int, th: int) -> pygame.Surface:
    surf = pygame.Surface((tw, th))
    surf.fill((40, 40, 40))
    pygame.draw.rect(surf, (70, 70, 70), surf.get_rect(), 2)
    return surf


def load_raw_surface(path: str, tw: int, th: int) -> pygame.Surface:
    try:
        return pygame.image.load(path).convert()
    except Exception:
        return make_placeholder(tw, th)


def ask_directory() -> str | None:
    """Získa adresár s fotkami bez pádu v windowed režime (bez stdin)."""
    if sys.stdin and sys.stdin.isatty():
        return input("Cesta k adresáru s fotkami: ").strip().strip('"').strip("'")

    if tk and filedialog:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Vyber adresar s fotkami")
        root.destroy()
        return selected or None

    return None


# ─── Asynchrónny loader ────────────────────────────────────────────────────────

class TileLoader:
    """Načítava dlaždice na pozadí; hotové výsledky posiela cez Queue."""

    def __init__(self):
        self._queue:  queue.Queue = queue.Queue()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, paths: list[str], tw: int, th: int):
        self.cancel()
        self._stop_ev.clear()
        # Vyprázdni frontu
        while not self._queue.empty():
            try: self._queue.get_nowait()
            except queue.Empty: break

        def worker():
            for idx, path in enumerate(paths):
                if self._stop_ev.is_set():
                    break
                try:
                    raw  = pygame.image.load(path)
                    surf = raw.convert()
                except Exception:
                    surf = make_placeholder(tw, th)
                self._queue.put((idx, path, surf))

        self._thread = threading.Thread(target=worker, daemon=True)
        self._thread.start()

    def cancel(self):
        self._stop_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def poll(self) -> list[tuple[int, str, pygame.Surface]]:
        """Vráti všetky hotové dlaždice, ktoré sú vo fronte."""
        results = []
        while True:
            try:
                results.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return results


# ─── Hlavná trieda aplikácie ───────────────────────────────────────────────────

class CollageApp:

    def __init__(self, image_paths: list[str], cols: int, rows: int,
                 win_w: int, win_h: int, fullscreen: bool, gap: int,
                 source_dir: str):
        self.image_paths  = image_paths
        self.source_dir   = source_dir
        self.cols         = cols
        self.rows         = rows
        self.gap          = gap
        self.layout_idx   = PRESET_LAYOUTS.index((cols, rows)) if (cols, rows) in PRESET_LAYOUTS else 0
        self.drag_idx: int | None = None
        self.drag_start_mouse = (0, 0)
        self.drag_start_offset = (0, 0)
        self.auto_reroll_enabled = False
        self.auto_reroll_next_at = 0
        self.mode = MODE_NORMAL
        self.menu_open = False
        self.status_text = ""
        self.status_until = 0
        self.dup_sort_dir = source_dir
        self.dup_groups: list[list[str]] = []
        self.dup_group_idx = 0
        self.dup_scroll_y = 0
        self.dup_click_map: list[tuple[pygame.Rect, int]] = []
        self.tile_meta: dict[str, str] = {}
        self.dup_scan_thread: threading.Thread | None = None
        self.dup_scan_result: list[list[str]] | None = None
        self.dup_scan_error: str | None = None
        # Progress tracking pre duplicate scan
        self.dup_scan_analyzed = 0
        self.dup_scan_total_files = 0

        pygame.init()
        pygame.display.set_caption("PhotoCollage")

        flags = pygame.RESIZABLE
        if fullscreen:
            flags = pygame.FULLSCREEN
            self.screen = pygame.display.set_mode((0, 0), flags)
        else:
            self.screen = pygame.display.set_mode((win_w, win_h), flags)

        self.W, self.H = self.screen.get_size()
        self.clock     = pygame.time.Clock()
        self.font      = pygame.font.SysFont("Segoe UI", 15)
        self.loader    = TileLoader()

        # Pole dlaždíc: každá bunka = {"raw": Surface|None, "surf": Surface|None, ...}
        self.tiles: list[dict] = []
        self._reroll()

    # ── Rozloženie ──────────────────────────────────────────────────────────────

    @property
    def tile_w(self) -> int:
        return max(1, (self.W - self.gap * (self.cols + 1)) // self.cols)

    @property
    def tile_h(self) -> int:
        usable_h = max(1, self.H - TOP_BAR_H)
        if self.mode == MODE_DUP_SORT:
            # Duplicate sorting: jedna viditelna 5x1 sekcia, zvyšok sa odscrolluje.
            return max(180, usable_h - DUP_INFO_H - self.gap * 3)
        return max(1, (usable_h - self.gap * (self.rows + 1)) // self.rows)

    def _tile_rect(self, idx: int) -> pygame.Rect:
        col = idx % self.cols
        row = idx // self.cols
        x   = self.gap + col * (self.tile_w + self.gap)
        y   = TOP_BAR_H + self.gap + row * (self.tile_h + self.gap)
        return pygame.Rect(x, y, self.tile_w, self.tile_h)

    def _mode_menu_rect(self) -> pygame.Rect:
        return pygame.Rect(MENU_X, MENU_Y, MENU_W, MENU_H)

    def _mode_menu_item_rects(self) -> list[tuple[pygame.Rect, str, str]]:
        """Vráti zoznam (rect, label, mode_id) pre každú položku dropdown menu."""
        r = self._mode_menu_rect()
        items = [
            ("Gallery",           MODE_GALLERY),
            ("Duplicate sorting", MODE_DUP_SORT),
        ]
        return [
            (pygame.Rect(r.x, r.bottom + 2 + i * (MENU_ITEM_H + 2), 220, MENU_ITEM_H), label, mode_id)
            for i, (label, mode_id) in enumerate(items)
        ]

    def _set_status(self, text: str, ms: int = 2500):
        self.status_text = text
        self.status_until = pygame.time.get_ticks() + ms

    def _collect_tile_metadata(self, path: str, surf: pygame.Surface) -> str:
        if path in self.tile_meta:
            return self.tile_meta[path]
        w, h = surf.get_size()
        fmt = Path(path).suffix.lower().lstrip(".") if path else "n/a"
        bits = surf.get_bitsize()
        txt = f"{w}x{h} | {bits}b | {fmt}"
        self.tile_meta[path] = txt
        return txt

    def _dup_page_info(self) -> tuple[int, int]:
        """Vráti aktuálnu a celkovú stranu duplicate scrollu."""
        if self.mode != MODE_DUP_SORT or not self.tiles:
            return 1, 1

        row_step = self.tile_h + self.gap
        page_h = max(1, row_step)
        total_h = self.gap + self.rows * row_step
        view_h = max(1, self.H - TOP_BAR_H)
        max_scroll = max(0, total_h - view_h)
        total_pages = max(1, math.ceil(total_h / page_h))
        current_page = min(total_pages, max(1, int(self.dup_scroll_y // page_h) + 1))
        if max_scroll == 0:
            return 1, 1
        return current_page, total_pages

    def _start_gallery_mode(self):
        self.mode = MODE_GALLERY
        self.menu_open = False
        self.auto_reroll_enabled = False
        self.drag_idx = None
        self.cols, self.rows = PRESET_LAYOUTS[self.layout_idx]
        self._reroll()

    def _exit_gallery_mode(self):
        self.mode = MODE_NORMAL
        self.menu_open = False
        self._reroll()

    def _start_duplicate_sort_mode(self):
        if cv2 is None or np is None:
            self._set_status("Duplicate sorting vyzaduje opencv-python + numpy.", 4000)
            return

        selected = ask_directory()
        if not selected:
            return

        # Nechaj UI responzivne: sken podobnosti bezi v background threade.
        self.dup_sort_dir = selected
        self.mode = MODE_DUP_SORT
        self.menu_open = False
        self.auto_reroll_enabled = False
        self.drag_idx = None
        self.dup_groups = []
        self.dup_group_idx = 0
        self.dup_scroll_y = 0
        self.tiles = []
        self.loader.cancel()

        self.dup_scan_result = None
        self.dup_scan_error = None
        self.dup_scan_analyzed = 0
        self.dup_scan_total_files = 0

        # Spočítaj fotky vopred pre progress bar
        all_paths = collect_images(selected)
        self.dup_scan_total_files = len(all_paths)

        def progress_cb(analyzed: int, total: int):
            self.dup_scan_analyzed = analyzed

        def worker():
            try:
                groups = group_similar_images(all_paths, progress_cb=progress_cb)
                self.dup_scan_result = groups
            except Exception as ex:
                self.dup_scan_error = str(ex)

        self.dup_scan_thread = threading.Thread(target=worker, daemon=True)
        self.dup_scan_thread.start()

    def _poll_duplicate_scan(self):
        if self.dup_scan_thread is None:
            return
        if self.dup_scan_thread.is_alive():
            return

        self.dup_scan_thread = None

        if self.dup_scan_error:
            self._set_status(f"Duplicate sorting chyba: {self.dup_scan_error}", 5000)
            self._exit_duplicate_sort_mode()
            return

        groups = self.dup_scan_result or []
        self.dup_scan_result = None
        if not groups:
            self._set_status("Nenasiel som ziadne podobne skupiny.", 3500)
            self._exit_duplicate_sort_mode()
            return

        self.dup_groups = groups
        self.dup_group_idx = 0
        self._load_duplicate_group()

    def _exit_duplicate_sort_mode(self):
        self.mode = MODE_NORMAL
        self.menu_open = False
        self.dup_scan_thread = None
        self.dup_scan_result = None
        self.dup_scan_error = None
        self.dup_groups = []
        self.dup_group_idx = 0
        self.dup_scroll_y = 0
        self.dup_click_map = []
        self.dup_scan_analyzed = 0
        self.dup_scan_total_files = 0
        self.image_paths = collect_images(self.source_dir)
        self.cols, self.rows = PRESET_LAYOUTS[self.layout_idx]
        self._reroll()

    def _load_duplicate_group(self):
        while self.dup_group_idx < len(self.dup_groups):
            group = [p for p in self.dup_groups[self.dup_group_idx] if os.path.isfile(p)]
            if len(group) < 2:
                self.dup_group_idx += 1
                continue
            self.cols = DUP_COLS
            self.rows = max(1, math.ceil(len(group) / DUP_COLS))
            self.tiles = [{"raw": None, "surf": None, "alpha": 255, "path": p,
                           "off_x": 0, "off_y": 0, "max_x": 0, "max_y": 0, "zoom": 1.0}
                          for p in group]
            self.dup_scroll_y = 0
            self.loader.start(group, self.tile_w, max(1, self.tile_h - DUP_INFO_H))
            self._set_status(f"Duplicate skupina {self.dup_group_idx + 1}/{len(self.dup_groups)}", 2000)
            return

        self._set_status("Duplicate sorting hotovy.", 2500)
        self._exit_duplicate_sort_mode()

    def _choose_duplicate_winner(self, tile_idx: int):
        if tile_idx >= len(self.tiles):
            return
        winner = self.tiles[tile_idx]["path"]
        for t in self.tiles:
            p = t["path"]
            bucket = "sorted" if p == winner else "flaws"
            self._move_path_to_bucket(p, bucket, base_dir=self.dup_sort_dir)

        self.dup_group_idx += 1
        self._load_duplicate_group()

    def _skip_duplicate_group(self):
        """Preskočí aktuálnu skupinu bez pohybu súborov."""
        self.dup_group_idx += 1
        self._set_status("Skupina preskočená.", 1200)
        self._load_duplicate_group()

    # ── Reroll ──────────────────────────────────────────────────────────────────

    def _reroll(self):
        if not self.image_paths:
            self.drag_idx = None
            self.tiles = []
            self.loader.cancel()
            return
        n = self.cols * self.rows
        selected = [random.choice(self.image_paths) for _ in range(n)]
        self.drag_idx = None
        self.tiles = [{"raw": None, "surf": None, "alpha": 0, "path": p,
                       "off_x": 0, "off_y": 0, "max_x": 0, "max_y": 0, "zoom": 1.0}
                      for p in selected]
        self.loader.start(selected, self.tile_w, self.tile_h)

    def _rebuild_after_resize(self):
        """Znovu načíta dlaždice po zmene veľkosti okna."""
        paths = [t["path"] for t in self.tiles]
        self.drag_idx = None
        self.tiles = [{"raw": None, "surf": None, "alpha": 0, "path": p,
                       "off_x": 0, "off_y": 0, "max_x": 0, "max_y": 0, "zoom": 1.0}
                      for p in paths]
        self.loader.start(paths, self.tile_w, self.tile_h)

    def _rebuild_scaled_tile(self, idx: int, focus_pos: tuple[int, int] | None = None):
        if idx >= len(self.tiles):
            return
        tile = self.tiles[idx]
        raw = tile.get("raw")
        if raw is None:
            return

        rect = self._tile_rect(idx)
        old = tile.get("surf")
        old_w, old_h = old.get_size() if old is not None else (rect.w, rect.h)
        old_off_x, old_off_y = tile["off_x"], tile["off_y"]

        target_h = rect.h - DUP_INFO_H if self.mode == MODE_DUP_SORT else rect.h
        scaled, _, _, max_x, max_y = scale_cover(raw, rect.w, max(1, target_h), zoom=tile["zoom"])
        new_w, new_h = scaled.get_size()

        if focus_pos is not None and old_w > 0 and old_h > 0:
            fx = max(0, min(rect.w, focus_pos[0] - rect.x))
            fy = max(0, min(rect.h, focus_pos[1] - rect.y))
            rx = (old_off_x + fx) / old_w
            ry = (old_off_y + fy) / old_h
            off_x = int(rx * new_w - fx)
            off_y = int(ry * new_h - fy)
        else:
            off_x = max_x // 2
            off_y = max_y // 2

        tile["surf"] = scaled
        tile["max_x"] = max_x
        tile["max_y"] = max_y
        tile["off_x"] = max(0, min(max_x, off_x))
        tile["off_y"] = max(0, min(max_y, off_y))

    def _fav_button_rect(self, idx: int) -> pygame.Rect:
        rect = self._tile_rect(idx)
        return pygame.Rect(rect.centerx - FAV_BTN_SIZE // 2, rect.y + 3, FAV_BTN_SIZE, FAV_BTN_SIZE)

    def _favorite_tile(self, idx: int):
        if idx >= len(self.tiles):
            return
        src = self.tiles[idx]["path"]
        if not os.path.isfile(src):
            return

        favs_dir = os.path.join(self.source_dir, "favs")
        os.makedirs(favs_dir, exist_ok=True)

        src_path = Path(src)
        dst = Path(favs_dir) / src_path.name
        n = 1
        while dst.exists():
            dst = Path(favs_dir) / f"{src_path.stem}_{n}{src_path.suffix}"
            n += 1

        try:
            shutil.move(str(src_path), str(dst))
        except Exception:
            return

        self.image_paths = collect_images(self.source_dir)
        if self.drag_idx == idx:
            self.drag_idx = None

        if not self.image_paths:
            placeholder = make_placeholder(self._tile_rect(idx).w, self._tile_rect(idx).h)
            self.tiles[idx]["path"] = ""
            self.tiles[idx]["raw"] = placeholder
            self.tiles[idx]["alpha"] = 0
            self.tiles[idx]["zoom"] = 1.0
            self._rebuild_scaled_tile(idx)
            return

        new_path = random.choice(self.image_paths)
        self.tiles[idx]["path"] = new_path
        self.tiles[idx]["raw"] = load_raw_surface(new_path, self.tile_w, self.tile_h)
        self.tiles[idx]["surf"] = None
        self.tiles[idx]["alpha"] = 0
        self.tiles[idx]["off_x"] = 0
        self.tiles[idx]["off_y"] = 0
        self.tiles[idx]["max_x"] = 0
        self.tiles[idx]["max_y"] = 0
        self.tiles[idx]["zoom"] = 1.0
        self._rebuild_scaled_tile(idx)

    def _move_path_to_bucket(self, src: str, bucket: str, base_dir: str | None = None) -> bool:
        if not src or not os.path.isfile(src):
            return False

        root = base_dir or self.source_dir
        bucket_dir = os.path.join(root, bucket)
        os.makedirs(bucket_dir, exist_ok=True)

        src_path = Path(src)
        dst = Path(bucket_dir) / src_path.name
        n = 1
        while dst.exists():
            dst = Path(bucket_dir) / f"{src_path.stem}_{n}{src_path.suffix}"
            n += 1

        try:
            shutil.move(str(src_path), str(dst))
            return True
        except Exception:
            return False

    def _space_rollover(self):
        # Pri SPACE odlož aktuálne fotky do /flaws, potom načítaj nový výber.
        for path in {t.get("path", "") for t in self.tiles}:
            self._move_path_to_bucket(path, "flaws")
        self.image_paths = collect_images(self.source_dir)
        self._reroll()

    def _tile_at_pos(self, pos: tuple[int, int]) -> int | None:
        for idx in range(len(self.tiles)):
            if self._tile_rect(idx).collidepoint(pos):
                return idx
        return None

    # ── Vstup ───────────────────────────────────────────────────────────────────

    def _handle_events(self) -> bool:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False

            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    if self.mode == MODE_DUP_SORT:
                        self._exit_duplicate_sort_mode()
                        continue
                    if self.mode == MODE_GALLERY:
                        self._exit_gallery_mode()
                        continue
                    return False

                if self.mode == MODE_DUP_SORT:
                    if ev.key == pygame.K_SPACE:
                        self._skip_duplicate_group()
                    continue

                if self.mode == MODE_GALLERY:
                    if ev.key == pygame.K_SPACE:
                        self._reroll()
                    if ev.key == pygame.K_g:
                        self._toggle_auto_reroll()
                    elif ev.key == pygame.K_r:
                        self._next_layout()
                    elif ev.key == pygame.K_f:
                        self._toggle_fullscreen()
                    continue

                elif ev.key == pygame.K_SPACE:
                    self._space_rollover()
                elif ev.key == pygame.K_r:
                    self._next_layout()
                elif ev.key == pygame.K_g:
                    self._toggle_auto_reroll()
                elif ev.key == pygame.K_f:
                    self._toggle_fullscreen()

            elif ev.type == pygame.VIDEORESIZE:
                self.W, self.H = ev.size
                if self.mode == MODE_DUP_SORT:
                    self._load_duplicate_group()
                else:
                    self._rebuild_after_resize()

            elif ev.type == pygame.MOUSEWHEEL and self.mode == MODE_DUP_SORT:
                total_h = self.gap + self.rows * (self.tile_h + self.gap)
                view_h = max(1, self.H - TOP_BAR_H)
                max_scroll = max(0, total_h - view_h)
                row_step = self.tile_h + self.gap
                self.dup_scroll_y = max(0, min(max_scroll, self.dup_scroll_y - ev.y * row_step))

            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                # Najprv skontroluj menu (najvyššia priorita)
                if self._mode_menu_rect().collidepoint(ev.pos):
                    self.menu_open = not self.menu_open
                    continue
                if self.menu_open:
                    for item_rect, label, mode_id in self._mode_menu_item_rects():
                        if item_rect.collidepoint(ev.pos):
                            if mode_id == MODE_GALLERY:
                                self._start_gallery_mode()
                            elif mode_id == MODE_DUP_SORT:
                                self._start_duplicate_sort_mode()
                            break
                    self.menu_open = False
                    continue

                # Duplicate sort: klik = výber víťaza
                if self.mode == MODE_DUP_SORT:
                    for rect, idx in self.dup_click_map:
                        if rect.collidepoint(ev.pos):
                            self._choose_duplicate_winner(idx)
                            break
                    continue

                # Normal / Gallery: fav tlačidlo (len normal) alebo drag
                idx = self._tile_at_pos(ev.pos)
                if idx is not None and idx < len(self.tiles):
                    if self.mode == MODE_NORMAL and self._fav_button_rect(idx).collidepoint(ev.pos):
                        self._favorite_tile(idx)
                        continue
                    tile = self.tiles[idx]
                    if tile["surf"] is not None and (tile["max_x"] > 0 or tile["max_y"] > 0):
                        self.drag_idx = idx
                        self.drag_start_mouse = ev.pos
                        self.drag_start_offset = (tile["off_x"], tile["off_y"])

            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 and self.mode in (MODE_NORMAL, MODE_GALLERY):
                idx = self._tile_at_pos(ev.pos)
                if idx is not None and idx < len(self.tiles):
                    tile = self.tiles[idx]
                    if tile["surf"] is not None:
                        # Otočenie bez zmeny zoom faktora.
                        tile["surf"] = pygame.transform.rotate(tile["surf"], -90)
                        tile["raw"] = pygame.transform.rotate(tile["raw"], -90)
                        tile["max_x"] = max(0, tile["surf"].get_width() - self._tile_rect(idx).w)
                        tile["max_y"] = max(0, tile["surf"].get_height() - self._tile_rect(idx).h)
                        tile["off_x"] = max(0, min(tile["max_x"], tile["off_x"]))
                        tile["off_y"] = max(0, min(tile["max_y"], tile["off_y"]))

            elif ev.type == pygame.MOUSEWHEEL and self.mode in (MODE_NORMAL, MODE_GALLERY):
                mx, my = pygame.mouse.get_pos()
                idx = self._tile_at_pos((mx, my))
                if idx is not None and idx < len(self.tiles):
                    tile = self.tiles[idx]
                    if tile["raw"] is not None:
                        tile["zoom"] = max(ZOOM_MIN, min(ZOOM_MAX, tile["zoom"] + ev.y * ZOOM_STEP))
                        self._rebuild_scaled_tile(idx, focus_pos=(mx, my))

            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (4, 5) and self.mode in (MODE_NORMAL, MODE_GALLERY):
                # Fallback pre starsie pygame verzie bez MOUSEWHEEL eventu.
                idx = self._tile_at_pos(ev.pos)
                if idx is not None and idx < len(self.tiles):
                    tile = self.tiles[idx]
                    if tile["raw"] is not None:
                        step = ZOOM_STEP if ev.button == 4 else -ZOOM_STEP
                        tile["zoom"] = max(ZOOM_MIN, min(ZOOM_MAX, tile["zoom"] + step))
                        self._rebuild_scaled_tile(idx, focus_pos=ev.pos)

            elif ev.type == pygame.MOUSEMOTION and self.drag_idx is not None and self.mode in (MODE_NORMAL, MODE_GALLERY):
                if self.drag_idx < len(self.tiles):
                    tile = self.tiles[self.drag_idx]
                    dx = ev.pos[0] - self.drag_start_mouse[0]
                    dy = ev.pos[1] - self.drag_start_mouse[1]
                    # "Ťahanie fotky": obsah ide za kurzorom, offset sa mení opačne.
                    tile["off_x"] = max(0, min(tile["max_x"], self.drag_start_offset[0] - dx))
                    tile["off_y"] = max(0, min(tile["max_y"], self.drag_start_offset[1] - dy))

            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                self.drag_idx = None

        return True

    def _next_layout(self):
        self.layout_idx = (self.layout_idx + 1) % len(PRESET_LAYOUTS)
        self.cols, self.rows = PRESET_LAYOUTS[self.layout_idx]
        self._reroll()

    def _toggle_auto_reroll(self):
        self.auto_reroll_enabled = not self.auto_reroll_enabled
        if self.auto_reroll_enabled:
            self.auto_reroll_next_at = pygame.time.get_ticks() + AUTO_REROLL_MS

    def _toggle_fullscreen(self):
        if self.screen.get_flags() & pygame.FULLSCREEN:
            self.screen = pygame.display.set_mode(
                (1280, 720), pygame.RESIZABLE)
        else:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        self.W, self.H = self.screen.get_size()
        self._rebuild_after_resize()

    # ── Render ──────────────────────────────────────────────────────────────────

    def _draw_top_menu(self):
        bar = pygame.Rect(0, 0, self.W, TOP_BAR_H)
        pygame.draw.rect(self.screen, (24, 24, 24), bar)
        pygame.draw.line(self.screen, (50, 50, 50), (0, TOP_BAR_H - 1), (self.W, TOP_BAR_H - 1))

        menu_r = self._mode_menu_rect()
        pygame.draw.rect(self.screen, (230, 230, 230), menu_r, border_radius=4)
        menu_txt = self.font.render("Rezim", True, (0, 0, 0))
        self.screen.blit(menu_txt, (menu_r.x + 10, menu_r.y + 3))

        if self.menu_open:
            for item_rect, label, mode_id in self._mode_menu_item_rects():
                is_active = (self.mode == mode_id)
                bg_col = (210, 230, 255) if is_active else (245, 245, 245)
                shadow = item_rect.inflate(2, 2)
                pygame.draw.rect(self.screen, (30, 30, 30), shadow)
                pygame.draw.rect(self.screen, bg_col, item_rect)
                pygame.draw.rect(self.screen, (80, 80, 80), item_rect, 1)
                item_txt = self.font.render(label, True, (0, 0, 0))
                self.screen.blit(item_txt, (item_rect.x + 8, item_rect.y + (item_rect.h - item_txt.get_height()) // 2))

        mode_labels = {MODE_NORMAL: "Normal", MODE_GALLERY: "Gallery", MODE_DUP_SORT: "Duplicate sorting"}
        mode_render = self.font.render(f"Aktivny: {mode_labels.get(self.mode, self.mode)}", True, (210, 210, 210))
        self.screen.blit(mode_render, (MENU_X + MENU_W + 16, MENU_Y + 3))

    def _draw_status(self):
        if not self.status_text or pygame.time.get_ticks() > self.status_until:
            return
        txt = self.font.render(self.status_text, True, (0, 0, 0))
        w = txt.get_width() + 16
        h = txt.get_height() + 8
        x = (self.W - w) // 2
        y = TOP_BAR_H + 6
        pygame.draw.rect(self.screen, (255, 255, 220), pygame.Rect(x, y, w, h), border_radius=6)
        pygame.draw.rect(self.screen, (80, 80, 80), pygame.Rect(x, y, w, h), 1, border_radius=6)
        self.screen.blit(txt, (x + 8, y + 4))

    def _draw_duplicate_mode(self):
        # Pokiaľ sken beží, zobraz live progress
        if self.dup_scan_thread is not None and self.dup_scan_thread.is_alive():
            analyzed = self.dup_scan_analyzed
            total = self.dup_scan_total_files
            progress_txt = f"Analýza: {analyzed}/{total} fotiek"
            rendered = self.font.render(progress_txt, True, (220, 220, 220))
            self.screen.blit(rendered, (MENU_X, TOP_BAR_H + 10))

            # Jednoduchý progress bar pod textom
            if total > 0:
                bar_x = MENU_X
                bar_y = TOP_BAR_H + 32
                bar_w = min(400, self.W - MENU_X * 2)
                bar_h = 10
                fill_w = int(bar_w * min(analyzed, total) / total)
                pygame.draw.rect(self.screen, (50, 50, 50), pygame.Rect(bar_x, bar_y, bar_w, bar_h), border_radius=4)
                if fill_w > 0:
                    pygame.draw.rect(self.screen, (80, 160, 255), pygame.Rect(bar_x, bar_y, fill_w, bar_h), border_radius=4)
            return

        self.dup_click_map = []
        total_h = self.gap + self.rows * (self.tile_h + self.gap)
        view_h = max(1, self.H - TOP_BAR_H)
        max_scroll = max(0, total_h - view_h)
        self.dup_scroll_y = max(0, min(max_scroll, self.dup_scroll_y))

        for idx, tile in enumerate(self.tiles):
            rect = self._tile_rect(idx).move(0, -self.dup_scroll_y)
            if rect.bottom < TOP_BAR_H or rect.top > self.H:
                continue
            if tile["surf"] is None:
                pygame.draw.rect(self.screen, (30, 30, 30), rect)
                continue

            pygame.draw.rect(self.screen, (20, 20, 20), rect)
            img_rect = pygame.Rect(rect.x, rect.y, rect.w, max(1, rect.h - DUP_INFO_H))

            surf = tile["surf"]
            src_w = min(img_rect.w, surf.get_width())
            src_h = min(img_rect.h, surf.get_height())
            area = pygame.Rect(tile["off_x"], tile["off_y"], src_w, src_h)
            dst_x = img_rect.x + (img_rect.w - src_w) // 2
            dst_y = img_rect.y + (img_rect.h - src_h) // 2
            self.screen.blit(surf, (dst_x, dst_y), area=area)

            info_rect = pygame.Rect(rect.x, rect.bottom - DUP_INFO_H, rect.w, DUP_INFO_H)
            pygame.draw.rect(self.screen, (255, 255, 255), info_rect)
            pygame.draw.rect(self.screen, (70, 70, 70), info_rect, 1)
            meta = self._collect_tile_metadata(tile["path"], tile["raw"])
            info_txt = self.font.render(meta, True, (0, 0, 0))
            self.screen.blit(info_txt, (info_rect.x + 4, info_rect.y + 2))

            self.dup_click_map.append((rect, idx))

    def _draw(self):
        self.screen.fill(BG_COLOR)

        if self.mode == MODE_DUP_SORT:
            self._draw_duplicate_mode()
            self._draw_hint()
            self._draw_status()
            self._draw_top_menu()   # menu vždy na vrchnej vrstve
            return

        for idx, tile in enumerate(self.tiles):
            rect = self._tile_rect(idx)
            if tile["surf"] is None:
                pygame.draw.rect(self.screen, (30, 30, 30), rect)
                continue

            pygame.draw.rect(self.screen, (20, 20, 20), rect)

            # Fade-in efekt
            if tile["alpha"] < 255:
                tile["alpha"] = min(255, tile["alpha"] + FADE_SPEED)

            surf = tile["surf"]
            src_w = min(rect.w, surf.get_width())
            src_h = min(rect.h, surf.get_height())
            area = pygame.Rect(tile["off_x"], tile["off_y"], src_w, src_h)
            dst_x = rect.x + (rect.w - src_w) // 2
            dst_y = rect.y + (rect.h - src_h) // 2
            if tile["alpha"] < 255:
                tmp = surf.copy()
                tmp.set_alpha(tile["alpha"])
                self.screen.blit(tmp, (dst_x, dst_y), area=area)
            else:
                self.screen.blit(surf, (dst_x, dst_y), area=area)

            # Favorite tlacidlo len v normal mode.
            if self.mode == MODE_NORMAL:
                fav_rect = self._fav_button_rect(idx)
                pygame.draw.circle(self.screen, (255, 215, 0), fav_rect.center, fav_rect.w // 2)
                pygame.draw.circle(self.screen, (30, 30, 30), fav_rect.center, fav_rect.w // 2, 1)

        self._draw_hint()
        self._draw_status()
        self._draw_top_menu()   # menu vždy na vrchnej vrstve

    def _draw_hint(self):
        """Malý HUD v dolnom rohu."""
        layout_txt = f"{self.cols}×{self.rows}"
        img_count  = len(self.image_paths)
        auto_txt   = "ON" if self.auto_reroll_enabled else "OFF"
        if self.mode == MODE_DUP_SORT:
            group_txt = f"{self.dup_group_idx + 1}/{max(1, len(self.dup_groups))}"
            page_txt = f"strana {self._dup_page_info()[0]}/{self._dup_page_info()[1]}"
            text = f"Duplicate sorting: LMB=vyber vitaza  SPACE=preskočiť  Wheel=scroll  ESC=späť   [skupina {group_txt} | {page_txt}]"
        elif self.mode == MODE_GALLERY:
            text = f"LMB=posun  RMB=rotacia  Wheel=zoom  SPACE=nový výber  R=rozloženie({layout_txt})  F=fullscreen  ESC=späť   [{img_count} fotiek]"
        else:
            text = f"LMB=posun  RMB=rotacia  Wheel=zoom  ●=oblubene  SPACE=flaws+nový výber  G=auto({auto_txt})  R=rozloženie({layout_txt})  F=fullscreen  ESC=koniec   [{img_count} fotiek]"
        rendered   = self.font.render(text, True, HINT_COLOR)
        x = self.W - rendered.get_width() - 12
        y = self.H - rendered.get_height() - 8
        bg = pygame.Surface((rendered.get_width() + 8, rendered.get_height() + 4),
                            pygame.SRCALPHA)
        bg.fill(HINT_BG)
        self.screen.blit(bg, (x - 4, y - 2))
        self.screen.blit(rendered, (x, y))

    # ── Hlavná slučka ───────────────────────────────────────────────────────────

    def run(self):
        running = True
        while running:
            running = self._handle_events()

            if self.mode == MODE_DUP_SORT:
                self._poll_duplicate_scan()

            if self.auto_reroll_enabled:
                now = pygame.time.get_ticks()
                if now >= self.auto_reroll_next_at:
                    self._reroll()
                    self.auto_reroll_next_at = now + AUTO_REROLL_MS

            # Prijať hotové dlaždice z loadera: (idx, path, raw_surface)
            for idx, path, raw_surf in self.loader.poll():
                if idx < len(self.tiles):
                    if self.tiles[idx]["path"] != path:
                        continue
                    self.tiles[idx]["raw"]   = raw_surf
                    self.tiles[idx]["alpha"] = 0   # spustí fade-in
                    self.tiles[idx]["zoom"]  = 1.0
                    self._rebuild_scaled_tile(idx)

            self._draw()
            pygame.display.flip()
            self.clock.tick(60)

        self.loader.cancel()
        pygame.quit()


# ─── Vstupný bod ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="PhotoCollage – náhodná koláž dlaždíc",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("-d", "--dir",        type=str,           help="Adresár s fotkami")
    p.add_argument("-c", "--cols",       type=int, default=4, help="Počet stĺpcov (default: 4)")
    p.add_argument("-r", "--rows",       type=int, default=1, help="Počet riadkov (default: 1)")
    p.add_argument("-W", "--width",      type=int, default=1280, help="Šírka okna (default: 1280)")
    p.add_argument("-H", "--height",     type=int, default=720,  help="Výška okna (default: 720)")
    p.add_argument("-g", "--gap",        type=int, default=GAP,  help=f"Medzera medzi dlaždicami px (default: {GAP})")
    p.add_argument("-f", "--fullscreen", action="store_true",    help="Spustiť na celú obrazovku")
    return p.parse_args()


def main():
    args = parse_args()

    # Pýtame sa interaktívne, ak adresár nebol zadaný
    if not args.dir:
        print("┌─────────────────────────────────────┐")
        print("│        PhotoCollage – Vitaj!         │")
        print("└─────────────────────────────────────┘")
        args.dir = ask_directory()
        if not args.dir:
            print("❌  Nebol zvolený adresár s fotkami. Spusť app znova alebo použij --dir PATH.")
            sys.exit(1)

    if not os.path.isdir(args.dir):
        print(f"❌  '{args.dir}' nie je platný adresár.")
        sys.exit(1)

    print(f"🔍  Hľadám obrázky v: {args.dir}")
    image_paths = collect_images(args.dir)

    if not image_paths:
        exts = ", ".join(sorted(SUPPORTED_EXT))
        print(f"❌  Nenašiel som žiadne podporované obrázky ({exts})")
        sys.exit(1)

    print(f"✅  Načítaných {len(image_paths)} obrázkov")
    print(f"🖼   Rozloženie: {args.cols}×{args.rows}  |  Okno: {args.width}×{args.height}")
    print("▶   Spúšťam aplikáciu…")

    app = CollageApp(
        image_paths  = image_paths,
        cols         = args.cols,
        rows         = args.rows,
        win_w        = args.width,
        win_h        = args.height,
        fullscreen   = args.fullscreen,
        gap          = args.gap,
        source_dir   = args.dir,
    )
    app.run()


if __name__ == "__main__":
    main()