#!/usr/bin/env python3
"""
mcmap.py - Render a top-down map of the explored terrain in a Minecraft Java Edition world.

Requirements:  Python 3.9+, numpy, Pillow       (pip install numpy pillow)
Optional:      lz4  (only needed if the world/server uses LZ4 region compression)

Supports chunk formats from 1.13 through current (1.18+ "sections/block_states" layout,
the older "Level/Sections" layout, and the pre-1.16 packed-across-longs bit layout).

Examples:
    python mcmap.py "%APPDATA%\\.minecraft\\saves\\My World"
    python mcmap.py ~/minecraft/world -o nether.png --dimension nether
    python mcmap.py ./world --bounds -1000 -1000 1000 1000 --grid 256 --scale 0.5
    python mcmap.py ./world --list-unknown        # see which blocks fell back to the default color
    python mcmap.py ./world --error-log errors.txt  # list every unreadable chunk and why
    python mcmap.py ./world --debug-chunk 120 -340  # full dump of the chunk at block X=120 Z=-340
    python mcmap.py ./world --find "*diamond_ore" --near 120 -340 --radius 500 --find-only
    python mcmap.py ./world -d nether --find ancient_debris --near 0 0

The world can be open in-game while this runs (files are only read), but chunks Minecraft
hasn't flushed to disk yet won't appear. Close the world or run /save-all for a complete map.
"""

import argparse
import csv
import fnmatch
import gzip
import json
import os
import re
import struct
import sys
import time
import traceback
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------------------
# NBT parsing
# --------------------------------------------------------------------------------------

_S_b = struct.Struct(">b")
_S_h = struct.Struct(">h")
_S_H = struct.Struct(">H")
_S_i = struct.Struct(">i")
_S_q = struct.Struct(">q")
_S_f = struct.Struct(">f")
_S_d = struct.Struct(">d")


class _NBT:
    """Minimal, fast-enough NBT reader. Returns dicts/lists/scalars; arrays become numpy."""

    __slots__ = ("b", "p")

    def __init__(self, buf):
        self.b = buf
        self.p = 0

    def root(self):
        if self.b[0] != 10:
            raise ValueError("NBT root is not a compound")
        self.p = 1
        self._str()  # root name (usually empty)
        return self._payload(10)

    def _str(self):
        n = _S_H.unpack_from(self.b, self.p)[0]
        self.p += 2
        s = bytes(self.b[self.p:self.p + n]).decode("utf-8", "replace")
        self.p += n
        return s

    def _payload(self, t):
        b = self.b
        p = self.p
        if t == 10:
            d = {}
            while True:
                tt = b[self.p]
                self.p += 1
                if tt == 0:
                    return d
                name = self._str()
                d[name] = self._payload(tt)
        if t == 1:
            self.p = p + 1
            return _S_b.unpack_from(b, p)[0]
        if t == 3:
            self.p = p + 4
            return _S_i.unpack_from(b, p)[0]
        if t == 8:
            return self._str()
        if t == 9:
            et = b[p]
            n = _S_i.unpack_from(b, p + 1)[0]
            self.p = p + 5
            items = [self._payload(et) for _ in range(max(n, 0))]
            if et == 10:
                # Since 1.21.5 a list may mix element types. On disk that is written as a list
                # of compounds, with each non-compound element wrapped as {"": value}.
                # (Block palettes do this when some entries are bare names and some have
                # Properties.) Unwrap those so callers see the real values.
                items = [x[""] if len(x) == 1 and "" in x else x for x in items]
            return items
        if t == 2:
            self.p = p + 2
            return _S_h.unpack_from(b, p)[0]
        if t == 4:
            self.p = p + 8
            return _S_q.unpack_from(b, p)[0]
        if t == 5:
            self.p = p + 4
            return _S_f.unpack_from(b, p)[0]
        if t == 6:
            self.p = p + 8
            return _S_d.unpack_from(b, p)[0]
        if t == 7:
            n = _S_i.unpack_from(b, p)[0]
            self.p = p + 4 + n
            return bytes(b[p + 4:p + 4 + n])
        if t == 11:
            n = _S_i.unpack_from(b, p)[0]
            self.p = p + 4 + 4 * n
            return np.frombuffer(b, dtype=">i4", count=n, offset=p + 4)
        if t == 12:
            n = _S_i.unpack_from(b, p)[0]
            self.p = p + 4 + 8 * n
            return np.frombuffer(b, dtype=">i8", count=n, offset=p + 4)
        raise ValueError(f"Unknown NBT tag type {t} at offset {p}")


def read_nbt(buf):
    return _NBT(buf).root()


# --------------------------------------------------------------------------------------
# Region (.mca) files
# --------------------------------------------------------------------------------------

_REGION_RE = re.compile(r"^r\.(-?\d+)\.(-?\d+)\.mca$")


def _lz4_block_decompress_py(src, dlen=None):
    """Pure-Python LZ4 block decoder, used when the 'lz4' package isn't installed."""
    dst = bytearray()
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        dst += src[i:i + lit]
        i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8)
        i += 2
        ml = token & 15
        if ml == 15:
            while True:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        if off == 0 or off > len(dst):
            raise ValueError("corrupt LZ4 block (bad match offset)")
        start = len(dst) - off
        if off >= ml:
            dst += dst[start:start + ml]
        else:  # overlapping copy = repeating pattern
            pat = bytes(dst[start:])
            dst += (pat * (ml // off + 1))[:ml]
    return bytes(dst)


try:
    import lz4.block as _lz4block

    def _lz4_block(chunk, dlen):
        return _lz4block.decompress(chunk, uncompressed_size=dlen)
except ImportError:
    _lz4block = None
    _lz4_block = _lz4_block_decompress_py


def _lz4_java_decompress(data):
    """Minecraft's LZ4 option uses lz4-java's LZ4BlockOutputStream framing."""
    out = bytearray()
    p = 0
    if data[:8] != b"LZ4Block":
        raise ValueError(f"LZ4 chunk without LZ4Block header (starts {bytes(data[:8])!r})")
    while p + 21 <= len(data):
        if data[p:p + 8] != b"LZ4Block":
            break
        token = data[p + 8]
        clen, dlen = struct.unpack_from("<ii", data, p + 9)
        p += 21
        chunk = data[p:p + clen]
        p += clen
        method = token & 0xF0
        if method == 0x10:
            out += chunk
        elif method == 0x20:
            out += _lz4_block(bytes(chunk), dlen)
        else:
            raise ValueError(f"Unknown LZ4Block method 0x{method:02x}")
        if dlen == 0:
            break
    return bytes(out)


COMPRESSION_NAMES = {1: "gzip", 2: "zlib", 3: "none", 4: "lz4", 127: "custom"}


def _decompress(ctype, payload):
    if ctype == 2:
        return zlib.decompress(payload)
    if ctype == 1:
        return gzip.decompress(payload)
    if ctype == 3:
        return payload
    if ctype == 4:
        return _lz4_java_decompress(payload)
    if ctype == 127:  # payload starts with the algorithm's name as an NBT-style string
        try:
            name = bytes(payload[2:2 + _S_H.unpack_from(payload, 0)[0]]).decode("utf-8", "replace")
        except Exception:
            name = "?"
        raise ValueError(f"Custom compression algorithm '{name}' (set by server software)")
    raise ValueError(f"Unknown chunk compression type {ctype}")


class ChunkError(Exception):
    """A chunk that couldn't be read, with enough context to diagnose why."""

    def __init__(self, stage, message, ctype=None, detail=None):
        super().__init__(message)
        self.stage, self.message, self.ctype, self.detail = stage, message, ctype, detail


def locate_chunk(path, cx, cz, data=None):
    """Return (data, start, length, ctype, sectors) for a chunk in a region file, or None."""
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    i = (cx & 31) + (cz & 31) * 32
    o = i * 4
    sector = (data[o] << 16) | (data[o + 1] << 8) | data[o + 2]
    count = data[o + 3]
    if sector == 0 or count == 0:
        return None
    start = sector * 4096
    if start + 5 > len(data):
        return data, start, None, None, count
    return data, start, _S_i.unpack_from(data, start)[0], data[start + 4], count


def read_chunk_payload(path, data, cx, cz):
    """Return (ctype, raw_compressed_payload) or raise ChunkError."""
    loc = locate_chunk(path, cx, cz, data)
    if loc is None:
        return None
    _, start, length, ctype, sectors = loc
    if length is None:
        raise ChunkError("header", "chunk offset points past end of region file "
                                   "(truncated file - backup taken mid-write?)")
    if length <= 1 or start + 4 + length > len(data):
        raise ChunkError("header", f"chunk length {length} runs past end of region file "
                                   "(truncated file - backup taken mid-write?)", ctype & 0x7F)
    if length > sectors * 4096:
        raise ChunkError("header", f"chunk length {length} exceeds its {sectors} allocated "
                                   "sectors (corrupt header or file copied mid-write)", ctype & 0x7F)
    if ctype & 0x80:  # oversized chunk stored externally in c.X.Z.mcc
        ext = os.path.join(os.path.dirname(path), f"c.{cx}.{cz}.mcc")
        if not os.path.exists(ext):
            raise ChunkError("header", "oversized chunk's external c.X.Z.mcc file is missing",
                             ctype & 0x7F)
        with open(ext, "rb") as f:
            return ctype & 0x7F, f.read()
    return ctype, data[start + 5:start + 4 + length]


def iter_region_chunks(path, chunk_filter=None):
    """Yield (cx, cz, ctype, nbt_root_or_ChunkError) for every chunk in a region file."""
    m = _REGION_RE.match(os.path.basename(path))
    rx, rz = int(m.group(1)), int(m.group(2))
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8192:
        if data:
            yield rx * 32, rz * 32, None, ChunkError(
                "header", f"region file is only {len(data)} bytes (needs 8192+ for its header)")
        return
    for i in range(1024):
        cx = rx * 32 + (i & 31)
        cz = rz * 32 + (i >> 5)
        if chunk_filter and not chunk_filter(cx, cz):
            continue
        try:
            got = read_chunk_payload(path, data, cx, cz)
        except ChunkError as e:
            yield cx, cz, e.ctype, e
            continue
        if got is None:
            continue
        ctype, payload = got
        try:
            raw = _decompress(ctype, payload)
        except Exception as e:
            yield cx, cz, ctype, ChunkError(
                "decompress", f"{COMPRESSION_NAMES.get(ctype, ctype)}: {type(e).__name__}: {e}",
                ctype)
            continue
        try:
            yield cx, cz, ctype, read_nbt(memoryview(raw))
        except Exception as e:
            yield cx, cz, ctype, ChunkError("nbt", f"{type(e).__name__}: {e}", ctype)


# --------------------------------------------------------------------------------------
# Block colors
# --------------------------------------------------------------------------------------

# Things we look *through* when finding the surface.
AIR = {"air", "cave_air", "void_air", "barrier", "light", "structure_void"}
SEE_THROUGH = {
    "grass", "short_grass", "tall_grass", "fern", "large_fern", "dead_bush", "short_dry_grass",
    "tall_dry_grass", "bush", "firefly_bush", "leaf_litter", "wildflowers",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower",
    "lily_of_the_valley", "wither_rose", "sunflower", "lilac", "rose_bush", "peony",
    "torchflower", "pitcher_plant", "pink_petals", "closed_eyeblossom", "open_eyeblossom",
    "torch", "wall_torch", "soul_torch", "soul_wall_torch", "redstone_torch",
    "redstone_wall_torch", "redstone_wire", "tripwire", "tripwire_hook", "string", "lever",
    "ladder", "vine", "cobweb",
    "sugar_cane", "sweet_berry_bush", "brown_mushroom", "red_mushroom", "nether_sprouts",
    "crimson_roots", "warped_roots", "glow_lichen", "sculk_vein", "hanging_roots",
    "spore_blossom", "cave_vines", "cave_vines_plant", "twisting_vines", "twisting_vines_plant",
    "weeping_vines", "weeping_vines_plant", "pale_hanging_moss", "small_dripleaf",
}
SEE_THROUGH_SUFFIXES = ("_sapling", "_tulip", "_button", "_pressure_plate", "_sign",
                        "_wall_sign", "_banner", "_wall_banner", "_head", "_skull",
                        "_coral_fan", "_coral_wall_fan", "_candle", "candle")
# Water and things that only live in water: drawn as water, depth measured through them.
WATERY = {"water", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant",
          "sea_pickle"}

WATER_RGB = (52, 87, 186)

# Rails are drawn as solid surface blocks (they used to be looked through like grass),
# so rail lines show up. Silver for plain rails; powered rails are gold so boosters
# are visible; detector/activator rails are red.
RAILS = {"rail": (192, 194, 200), "powered_rail": (214, 168, 38),
         "detector_rail": (150, 62, 50), "activator_rail": (150, 62, 50)}

COLORS = {
    **RAILS,
    # natural terrain
    "grass_block": (110, 158, 66), "dirt": (134, 96, 67), "coarse_dirt": (119, 85, 59),
    "rooted_dirt": (144, 103, 76), "podzol": (91, 63, 24), "mycelium": (111, 99, 105),
    "dirt_path": (148, 122, 65), "farmland": (110, 73, 45), "mud": (60, 57, 60),
    "moss_block": (89, 110, 45), "pale_moss_block": (106, 112, 102), "clay": (160, 166, 179),
    "gravel": (131, 127, 126), "sand": (219, 207, 163), "red_sand": (190, 102, 33),
    "sandstone": (216, 203, 155), "red_sandstone": (186, 99, 29),
    "stone": (125, 125, 125), "cobblestone": (122, 122, 122), "mossy_cobblestone": (110, 118, 94),
    "granite": (149, 103, 85), "diorite": (188, 188, 188), "andesite": (136, 136, 136),
    "tuff": (108, 109, 102), "calcite": (223, 224, 220), "deepslate": (80, 80, 82),
    "cobbled_deepslate": (77, 77, 80), "bedrock": (85, 85, 85), "obsidian": (21, 18, 30),
    "snow": (249, 254, 254), "snow_block": (249, 254, 254), "powder_snow": (248, 253, 253),
    "ice": (145, 183, 253), "packed_ice": (141, 180, 250), "blue_ice": (116, 167, 253),
    "lava": (207, 92, 15), "magma_block": (142, 63, 31),
    "pointed_dripstone": (129, 102, 89), "dripstone_block": (134, 107, 92),
    "amethyst_block": (133, 97, 191), "budding_amethyst": (132, 96, 186),
    "lily_pad": (32, 128, 48), "cactus": (85, 127, 43), "pumpkin": (198, 118, 24),
    "melon": (111, 145, 30), "hay_block": (166, 136, 38), "bamboo": (94, 144, 28),
    "big_dripleaf": (112, 142, 52), "azalea": (101, 124, 47), "flowering_azalea": (112, 121, 82),
    "mangrove_roots": (74, 59, 38), "muddy_mangrove_roots": (70, 59, 45),
    "brown_mushroom_block": (149, 111, 81), "red_mushroom_block": (200, 46, 45),
    "mushroom_stem": (203, 196, 185), "terracotta": (152, 94, 67), "suspicious_sand": (217, 204, 159),
    # leaves (untinted approximations of typical biome tints)
    "oak_leaves": (59, 110, 33), "birch_leaves": (96, 131, 61), "spruce_leaves": (55, 90, 55),
    "jungle_leaves": (48, 120, 22), "acacia_leaves": (88, 120, 30), "dark_oak_leaves": (48, 98, 24),
    "mangrove_leaves": (68, 120, 36), "cherry_leaves": (229, 173, 194),
    "azalea_leaves": (90, 115, 44), "flowering_azalea_leaves": (100, 111, 61),
    "pale_oak_leaves": (138, 145, 136),
    # nether
    "netherrack": (97, 38, 38), "crimson_nylium": (130, 31, 31), "warped_nylium": (43, 114, 101),
    "soul_sand": (81, 62, 50), "soul_soil": (75, 57, 46), "basalt": (80, 81, 86),
    "blackstone": (42, 36, 41), "glowstone": (171, 131, 84), "nether_wart_block": (114, 2, 2),
    "warped_wart_block": (22, 119, 121), "shroomlight": (240, 146, 70), "nether_gold_ore": (115, 54, 42),
    "ancient_debris": (94, 66, 58), "nether_quartz_ore": (117, 65, 62), "crying_obsidian": (32, 10, 60),
    # end
    "end_stone": (219, 222, 158), "purpur_block": (169, 125, 169), "end_stone_bricks": (218, 224, 162),
    "chorus_plant": (93, 57, 93), "chorus_flower": (151, 120, 151),
    # common builds
    "glass": (200, 220, 230), "bricks": (150, 97, 83), "stone_bricks": (122, 121, 122),
    "smooth_basalt": (72, 72, 78),
    "polished_basalt": (99, 98, 100), "bone_block": (229, 225, 207), "sea_lantern": (172, 199, 190),
    "spawner": (36, 46, 62), "chain": (54, 58, 67), "lantern": (106, 91, 83),
    "soul_lantern": (71, 99, 114), "big_dripleaf_stem": (90, 115, 44), "cocoa": (150, 87, 26),
    "sculk_sensor": (7, 70, 84), "sculk_catalyst": (15, 31, 38), "sculk_shrieker": (198, 205, 169),
    "wheat": (166, 151, 73), "potatoes": (84, 135, 47), "carrots": (81, 124, 37),
    "beetroots": (94, 120, 42), "melon_stem": (101, 140, 50), "pumpkin_stem": (101, 140, 50),
    "bee_nest": (202, 160, 74), "fire": (217, 125, 29), "soul_fire": (51, 192, 198),
    "campfire": (110, 88, 54), "composter": (112, 70, 31), "bell": (253, 229, 96),
    "ochre_froglight": (250, 245, 206), "verdant_froglight": (229, 244, 228),
    "pearlescent_froglight": (245, 240, 239), "cartography_table": (103, 87, 67),
    "wet_sponge": (171, 181, 70), "nether_portal": (88, 15, 200), "brewing_stand": (122, 100, 80),
    "carved_pumpkin": (198, 118, 24), "jack_o_lantern": (214, 152, 52),
    "blast_furnace": (108, 108, 107), "smoker": (107, 106, 104), "lectern": (173, 137, 83),
    "flower_pot": (124, 68, 53),
    "smooth_stone": (159, 159, 159), "quartz_block": (235, 229, 222), "bookshelf": (117, 94, 59),
    "crafting_table": (120, 73, 42), "furnace": (110, 110, 110), "chest": (162, 113, 47),
    "barrel": (135, 102, 58), "iron_block": (220, 220, 220), "gold_block": (246, 208, 61),
    "diamond_block": (98, 237, 228), "emerald_block": (42, 203, 87), "lapis_block": (30, 67, 140),
    "redstone_block": (175, 24, 5), "coal_block": (16, 15, 15), "copper_block": (192, 107, 79),
    "prismarine": (99, 156, 151), "sponge": (195, 192, 74), "tnt": (182, 63, 50),
    "slime_block": (111, 192, 91), "honey_block": (251, 185, 52), "target": (229, 176, 168),
    "sculk": (12, 29, 36), "reinforced_deepslate": (80, 82, 78),
}

DYE = {
    "white": (233, 236, 236), "orange": (240, 118, 19), "magenta": (189, 68, 179),
    "light_blue": (58, 175, 217), "yellow": (248, 197, 39), "lime": (112, 185, 25),
    "pink": (237, 141, 172), "gray": (62, 68, 71), "light_gray": (142, 142, 134),
    "cyan": (21, 137, 145), "purple": (121, 42, 172), "blue": (53, 57, 157),
    "brown": (114, 71, 40), "green": (84, 109, 27), "red": (160, 39, 34), "black": (20, 21, 25),
}
_DYE_ORDER = sorted(DYE, key=len, reverse=True)  # match "light_blue" before "blue"

WOOD = {"oak": (162, 130, 78), "spruce": (114, 84, 48), "birch": (192, 175, 121),
        "jungle": (160, 115, 80), "acacia": (168, 90, 50), "dark_oak": (66, 43, 20),
        "mangrove": (117, 54, 48), "cherry": (226, 178, 172), "pale_oak": (227, 217, 214),
        "bamboo": (193, 173, 80), "crimson": (101, 48, 70), "warped": (43, 104, 99)}
_WOOD_ORDER = sorted(WOOD, key=len, reverse=True)

# Substring fallbacks, checked in order.
_FALLBACKS = [
    ("water", WATER_RGB), ("lava", (207, 92, 15)), ("leaves", (59, 110, 33)),
    ("deepslate", (80, 80, 82)), ("blackstone", (42, 36, 41)), ("netherrack", (97, 38, 38)),
    ("nether_brick", (44, 22, 26)), ("end_stone", (219, 222, 158)), ("purpur", (169, 125, 169)),
    ("prismarine", (99, 156, 151)), ("red_sandstone", (186, 99, 29)), ("sandstone", (216, 203, 155)),
    ("red_sand", (190, 102, 33)), ("sand", (219, 207, 163)), ("snow", (249, 254, 254)),
    ("ice", (145, 183, 253)), ("copper", (192, 107, 79)), ("quartz", (235, 229, 222)),
    ("brick", (150, 97, 83)), ("tuff", (108, 109, 102)), ("granite", (149, 103, 85)),
    ("diorite", (188, 188, 188)), ("andesite", (136, 136, 136)), ("cobblestone", (122, 122, 122)),
    ("stone", (125, 125, 125)), ("_ore", (120, 120, 120)), ("glass", (200, 220, 230)),
    ("coral", (180, 80, 120)), ("mud", (60, 57, 60)), ("moss", (89, 110, 45)),
    ("iron", (200, 200, 200)), ("gold", (246, 208, 61)), ("amethyst", (133, 97, 191)),
]
DEFAULT_RGB = (128, 128, 128)

_color_cache = {}


def block_color(name):
    """Return (rgb, known) for a block name without the 'minecraft:' prefix."""
    hit = _color_cache.get(name)
    if hit is not None:
        return hit
    rgb, known = DEFAULT_RGB, True
    if name in COLORS:
        rgb = COLORS[name]
    else:
        dye = next((d for d in _DYE_ORDER if name.startswith(d + "_")), None)
        wood = next((w for w in _WOOD_ORDER if name.startswith(w + "_")), None)
        if dye and any(k in name for k in ("wool", "concrete", "terracotta", "carpet", "glass",
                                           "bed", "shulker_box", "candle", "banner")):
            rgb = DYE[dye]
            if "terracotta" in name and "glazed" not in name:
                rgb = tuple(int(c * 0.6 + t * 0.4) for c, t in zip(rgb, (152, 94, 67)))
        elif name.startswith("potted_"):
            rgb = (124, 68, 53)
        elif name.startswith("stripped_") and any(name[9:].startswith(w + "_") for w in WOOD):
            rgb = WOOD[next(w for w in _WOOD_ORDER if name[9:].startswith(w + "_"))]
        elif wood and any(k in name for k in ("log", "wood", "stem", "hyphae")):
            rgb = (102, 81, 51) if wood not in ("crimson", "warped", "cherry", "pale_oak", "birch") \
                else tuple(int(c * 0.8) for c in WOOD[wood])
        elif wood:  # planks, slabs, stairs, fences, doors, roofs...
            rgb = WOOD[wood]
        else:
            for key, c in _FALLBACKS:
                if key in name:
                    rgb = c
                    break
            else:
                known = False
    _color_cache[name] = (rgb, known)
    return rgb, known


def classify(name):
    """0 = look through, 1 = water-ish, 2 = solid surface."""
    if name in AIR or name in SEE_THROUGH or name.endswith(SEE_THROUGH_SUFFIXES):
        return 0
    if name in WATERY:
        return 1
    return 2


# --------------------------------------------------------------------------------------
# Chunk decoding
# --------------------------------------------------------------------------------------

def unpack_indices(data, palette_len, spanning, count=4096, clamp=True):
    """Decode a packed long array of palette indices."""
    if data is None or len(data) == 0 or palette_len <= 1:
        return np.zeros(count, dtype=np.intp)
    bits = max(4, (palette_len - 1).bit_length())
    longs = np.asarray(data).astype(np.int64).view(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    if not spanning:  # 1.16+: values never straddle two longs
        per = 64 // bits
        shifts = np.arange(per, dtype=np.uint64) * np.uint64(bits)
        vals = ((longs[:, None] >> shifts[None, :]) & mask).reshape(-1)
    else:  # 1.13 - 1.15: one continuous bit stream
        pos = np.arange(count, dtype=np.int64) * bits
        li = np.minimum(pos >> 6, len(longs) - 1)
        sh = (pos & 63).astype(np.uint64)
        vals = longs[li] >> sh
        over = (pos & 63) + bits > 64
        if over.any():
            nxt = longs[np.minimum(li[over] + 1, len(longs) - 1)]
            vals[over] |= nxt << (np.uint64(64) - sh[over])
        vals &= mask
    if vals.size < count:
        vals = np.concatenate([vals, np.zeros(count - vals.size, dtype=np.uint64)])
    if not clamp:
        return vals[:count].astype(np.intp)
    return np.minimum(vals[:count], palette_len - 1).astype(np.intp)


# Palette entries that were compounds with no recognizable block name, by their key set.
# Counted per worker and reported in the diagnostics so a format change can't hide silently.
UNNAMED_ENTRIES = Counter()
UNNAMED_SAMPLES = {}


def _name_from_compound(p):
    """Find the block id in a palette compound that has no 'Name' key."""
    for k in ("name", "id", "Id", "block", "Block"):
        v = p.get(k)
        if isinstance(v, (str, bytes)):
            return v
    ns_id = re.compile(r"[a-z0-9_.-]+:[a-z0-9_./-]+")
    for v in p.values():  # any namespaced id value, e.g. {"block": "minecraft:rail"}
        if isinstance(v, str) and ns_id.fullmatch(v):
            return v
    for k in p:  # or a namespaced id used as the key, e.g. {"minecraft:rail": {shape: ...}}
        if ns_id.fullmatch(k):
            return k
    key = tuple(sorted(p.keys()))
    UNNAMED_ENTRIES[key] += 1
    UNNAMED_SAMPLES.setdefault(key, repr(p)[:200])
    return "minecraft:air"


def palette_name(p):
    """Block name from a palette entry, without namespace or block-state properties.

    Older versions store each entry as a compound ({Name: "minecraft:stone", Properties: {...}});
    newer versions (seen at DataVersion 5023 / 26.x) can store a plain string instead.
    Handle both, plus a string that carries inline state like "minecraft:oak_log[axis=y]".
    """
    if isinstance(p, dict):
        name = p.get("Name")
        if not isinstance(name, (str, bytes)):
            name = _name_from_compound(p)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
    elif isinstance(p, (str, bytes)):
        name = p.decode("utf-8", "replace") if isinstance(p, bytes) else p
    else:
        name = "minecraft:air"
    if name.lstrip().startswith("{"):  # SNBT compound written as a string
        m = re.search(r'Name\s*:\s*"?([A-Za-z0-9_.:/-]+)', name)
        name = m.group(1) if m else "minecraft:air"
    for sep in ("[", "{"):
        i = name.find(sep)
        if i >= 0:
            name = name[:i]
    return name.strip().split(":", 1)[-1] or "air"


# Every generation status Minecraft has used since 1.13. Anything else means the format changed.
KNOWN_STATUSES = {
    "empty", "structure_starts", "structure_references", "biomes", "noise", "surface", "carvers",
    "liquid_carvers", "features", "initialize_light", "light", "spawn", "heightmaps", "full",
    "noise_biomes", "terrain",  # 26.4
    "base", "carved", "liquid_carved", "decorated", "lighted", "mobs_spawned", "finalized", "fullchunk",
    "postprocessed",  # 1.13
}

# Generation steps at or after ore/feature placement (1.18+ names, then 1.13-1.17 names).
# --find searches these chunks even if they aren't fully generated yet.
FEATURES_DONE = {"features", "initialize_light", "light", "spawn", "full",
                 "decorated", "lighted", "mobs_spawned", "finalized", "fullchunk", "postprocessed"}

_find_cache = {}

FINISHED = {"full", "fullchunk", "postprocessed"}  # the last two are from 1.13


class ChunkFormatError(Exception):
    """A chunk parsed fine, but its contents don't look like any known chunk format."""


def chunk_status(level):
    """
    (status, pending): the generation status without its namespace ('' if there is none), and
    whether the chunk is finished but waiting for Minecraft to complete a format upgrade.

    26.4 renamed "Status" to "status". When it upgrades an older chunk that no player has come
    close to yet, it also saves it with an early status (noise_biomes) plus
    "retrogen": {"target_status": "minecraft:full"}. Its blocks are all there; only biomes and
    light are redone later. So the target is the status that matters. 1.18 did the same with
    "below_zero_retrogen".
    """
    def clean(v):
        return v.split(":")[-1] if isinstance(v, str) else ""

    status = clean(level.get("Status")) or clean(level.get("status"))
    if status not in FINISHED:
        for key in ("retrogen", "below_zero_retrogen"):
            entry = level.get(key)
            if isinstance(entry, dict) and clean(entry.get("target_status")) == "full":
                return "full", True
    return status, False


def find_match(name, patterns):
    """Does a block name match any --find pattern (exact name or shell-style wildcard)?"""
    hit = _find_cache.get(name)
    if hit is None:
        hit = _find_cache[name] = any(fnmatch.fnmatchcase(name, p) for p in patterns)
    return hit


def render_chunk(root, opts, unknown, found=None, cx=0, cz=0):
    """
    Returns (rgb[16,16,3] uint8, height[16,16] int16, valid[16,16] bool, water[16,16] bool)
    or a string explaining why the chunk was skipped (not generated, only air, ...).
    Raises ChunkFormatError if the chunk should have been drawn but isn't understood.
    Arrays are indexed [z, x] within the chunk.

    If opts["find"] is set and `found` is a list, (block_name, int32[N,3] of x,y,z) entries
    are appended for every matching block. With opts["find_only"] the map work is skipped
    and the string "find-only" is returned.
    """
    dv = root.get("DataVersion", 0)
    level = root["Level"] if "Level" in root else root
    status, _ = chunk_status(level)
    if not status:
        raise ChunkFormatError(f"no generation status (DataVersion {dv}, keys: "
                               f"{', '.join(sorted(level))})")
    if status not in KNOWN_STATUSES:
        raise ChunkFormatError(f"unknown generation status '{status}' (DataVersion {dv})")
    full = opts["include_partial"] or status in FINISHED
    patterns = opts.get("find")
    searching = bool(patterns) and found is not None \
        and status in FEATURES_DONE
    skip_reason = f"not fully generated (status '{status}')"
    if opts.get("find_only") and not searching:
        return "find-only"
    if not full and (level.get("InhabitedTime") or 0) > 0:
        # Only finished chunks count the time players spend near them.
        raise ChunkFormatError(f"players have been here, but its status is '{status}' "
                               f"(DataVersion {dv})")
    if not full and not searching:
        return skip_reason

    sections = level.get("sections") or level.get("Sections") or []
    spanning = dv < 2529  # before 20w17a (1.16), values could straddle longs
    parsed = {}
    has_blocks = False
    for s in sections:
        y = s.get("Y")
        if y is None:
            continue
        if "block_states" in s:
            pal = s["block_states"].get("palette")
            data = s["block_states"].get("data")
        else:
            pal, data = s.get("Palette"), s.get("BlockStates")
        if not pal:
            continue
        has_blocks = True
        names = [palette_name(p) for p in pal]
        if len(names) == 1 and names[0] in AIR:
            continue
        parsed[y] = (names, data)
    if not has_blocks and dv >= 2860:  # 1.18+ stores every section, even ones with only air
        keys = sorted({k for s in sections if isinstance(s, dict) for k in s})
        raise ChunkFormatError(f"no block data in any of its {len(sections)} sections "
                               f"(DataVersion {dv}, section keys: {', '.join(keys) or 'none'})")
    if not parsed:
        return "only air"

    lo, hi = min(parsed), max(parsed)
    H = (hi - lo + 1) * 16
    kind = np.zeros((H, 16, 16), dtype=np.uint8)
    cid = np.zeros((H, 16, 16), dtype=np.uint16)
    local_ids, colors = {}, []

    for y, (names, data) in parsed.items():
        ids = np.empty(len(names), dtype=np.uint16)
        kinds = np.empty(len(names), dtype=np.uint8)
        for i, n in enumerate(names):
            j = local_ids.get(n)
            if j is None:
                j = local_ids[n] = len(colors)
                rgb, known = block_color(n)
                colors.append(rgb)
                if not known and classify(n) == 2:
                    unknown[n] += 1
            ids[i] = j
            kinds[i] = 0 if (n in RAILS and opts.get("rails") == "none") else classify(n)
        idx = unpack_indices(data, len(names), spanning).reshape(16, 16, 16)  # [y, z, x]
        r = (y - lo) * 16
        kind[r:r + 16] = kinds[idx]
        cid[r:r + 16] = ids[idx]

    if searching:
        y_lo, y_hi = opts.get("find_y", (None, None))
        for name, j in local_ids.items():
            if not find_match(name, patterns):
                continue
            pos = np.argwhere(cid == j)  # [row, z, x]
            if not len(pos):
                continue
            xyz = np.empty((len(pos), 3), dtype=np.int32)
            xyz[:, 0] = cx * 16 + pos[:, 2]
            xyz[:, 1] = lo * 16 + pos[:, 0]
            xyz[:, 2] = cz * 16 + pos[:, 1]
            if y_lo is not None:
                xyz = xyz[xyz[:, 1] >= y_lo]
            if y_hi is not None:
                xyz = xyz[xyz[:, 1] <= y_hi]
            if len(xyz):
                found.append((name, xyz))
    if opts.get("find_only"):
        return "find-only"
    if not full:
        return skip_reason

    top_world_y = lo * 16 + H - 1
    # Flip so row 0 is the highest block, then apply a ceiling if requested.
    K = kind[::-1]
    C = cid[::-1]
    if opts["ceiling"] is not None:
        cut = top_world_y - opts["ceiling"]
        if cut >= H:
            return "entirely above --ceiling"
        if cut > 0:
            K, C = K[cut:], C[cut:]
            top_world_y -= cut

    look_through = K == 0
    candidate = ~look_through
    if opts["need_air_above"]:  # e.g. the Nether: skip the bedrock roof
        candidate &= np.maximum.accumulate(look_through, axis=0)
    valid = candidate.any(axis=0)
    first = candidate.argmax(axis=0)  # [z, x]
    zz, xx = np.indices((16, 16))

    height = (top_world_y - first).astype(np.int16)
    surf_kind = K[first, zz, xx]
    surf_c = C[first, zz, xx]
    palette_rgb = np.array(colors, dtype=np.float32)
    rgb = palette_rgb[surf_c]
    dbg = opts.get("_debug")
    if dbg is not None:
        by_id = list(local_ids)
        dbg["surface"] = Counter(by_id[i] for i in surf_c[valid].ravel())

    water = valid & (surf_kind == 1)
    if water.any():
        rows = np.arange(K.shape[0])[:, None, None]
        floor_mask = (K == 2) & (rows > first[None])
        has_floor = floor_mask.any(axis=0)
        floor = floor_mask.argmax(axis=0)
        depth = np.where(has_floor, floor - first, 64).astype(np.float32)
        floor_rgb = palette_rgb[C[floor, zz, xx]]
        # Shallow water shows the bottom; deep water goes dark blue.
        a = np.clip(0.55 + depth * 0.05, 0.55, 1.0)[..., None]
        wrgb = np.array(WATER_RGB, dtype=np.float32) * a + floor_rgb * (1 - a)
        dark = np.clip(1.08 - depth * 0.012, 0.6, 1.08)[..., None]
        rgb = np.where(water[..., None], wrgb * dark, rgb)

    if opts.get("rails") == "all":
        # Also show rails that are covered (tunnels, under roofs or leaves, underwater).
        rail_ids = [j for n, j in local_ids.items() if n in RAILS]
        if rail_ids:
            mask = np.isin(C, rail_ids)
            min_y = opts.get("rail_min_y")
            if min_y is not None:
                rows = top_world_y - np.arange(C.shape[0])
                mask &= (rows >= min_y)[:, None, None]
            buried = mask.any(axis=0) & valid & ~np.isin(surf_c, rail_ids)
            if buried.any():
                a = opts.get("buried_rail_alpha", 0.8)
                rc = np.array(opts.get("buried_rail_rgb", RAILS["rail"]), dtype=np.float32)
                rgb[buried] = rgb[buried] * (1 - a) + rc * a

    rgb[~valid] = 0
    return np.clip(rgb, 0, 255).astype(np.uint8), height, valid, water


_DIGITS = re.compile(r"\d+")


def _where(exc):
    """'func:line' of the innermost frame in this file, for render-stage errors."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if os.path.basename(f.filename) == os.path.basename(__file__)]
    f = frames[-1] if frames else traceback.extract_tb(exc.__traceback__)[-1]
    return f"{f.name}:{f.lineno}"


class Stats:
    """Per-run diagnostics, merged across worker processes."""

    def __init__(self):
        self.compression = Counter()   # compression name -> chunks
        self.dv_ok = Counter()         # DataVersion -> chunks rendered
        self.dv_err = Counter()        # DataVersion -> chunks that failed after parsing
        self.skipped = Counter()       # reason -> chunks
        self.pending = 0               # rendered chunks still waiting for a Minecraft upgrade
        self.errors = Counter()        # (stage, normalized message) -> chunks
        self.samples = {}              # same key -> [(cx, cz, full message), ...]
        self.extents = {}              # same key -> [min cx, min cz, max cx, max cz]
        self.log = []                  # every failure, if --error-log was given
        self.unnamed = Counter()       # palette compound key-sets with no block name
        self.unnamed_samples = {}

    def error(self, stage, msg, cx, cz, keep_log):
        key = (stage, _DIGITS.sub("#", msg))
        self.errors[key] += 1
        s = self.samples.setdefault(key, [])
        if len(s) < 3:
            s.append((cx, cz, msg))
        self._extend(key, (cx, cz, cx, cz))
        if keep_log:
            self.log.append(f"chunk {cx},{cz} (blocks {cx * 16},{cz * 16})\t{stage}\t{msg}")

    def _extend(self, key, box):
        e = self.extents.setdefault(key, list(box))
        e[:] = min(e[0], box[0]), min(e[1], box[1]), max(e[2], box[2]), max(e[3], box[3])

    def merge(self, o):
        self.pending += o.pending
        for k, box in o.extents.items():
            self._extend(k, box)
        for a in ("compression", "dv_ok", "dv_err", "skipped", "errors"):
            getattr(self, a).update(getattr(o, a))
        for k, v in o.samples.items():
            s = self.samples.setdefault(k, [])
            s.extend(v[:3 - len(s)])
        self.log.extend(o.log)
        self.unnamed.update(o.unnamed)
        for k, v in o.unnamed_samples.items():
            self.unnamed_samples.setdefault(k, v)

    @property
    def error_count(self):
        return sum(self.errors.values())


def process_region(path, opts):
    bounds = opts["chunk_bounds"]
    keep_log = opts["keep_log"]
    flt = None
    if bounds:
        x0, z0, x1, z1 = bounds
        flt = lambda cx, cz: x0 <= cx <= x1 and z0 <= cz <= z1  # noqa: E731
    out, unknown, st, found = [], Counter(), Stats(), []
    try:
        for cx, cz, ctype, root in iter_region_chunks(path, flt):
            st.compression[COMPRESSION_NAMES.get(ctype, str(ctype))] += 1
            if isinstance(root, ChunkError):
                st.error(root.stage, root.message, cx, cz, keep_log)
                continue
            dv = root.get("DataVersion", 0) if isinstance(root, dict) else 0
            try:
                r = render_chunk(root, opts, unknown, found, cx, cz)
            except ChunkFormatError as e:
                st.dv_err[dv] += 1
                st.error("format", str(e), cx, cz, keep_log)
                continue
            except Exception as e:
                st.dv_err[dv] += 1
                st.error("render", f"{type(e).__name__} at {_where(e)}: {e} (DataVersion {dv})",
                         cx, cz, keep_log)
                continue
            if r == "find-only":
                st.dv_ok[dv] += 1
            elif isinstance(r, str):
                st.skipped[r] += 1
            else:
                st.dv_ok[dv] += 1
                st.pending += chunk_status(root["Level"] if "Level" in root else root)[1]
                out.append((cx, cz) + r)
    except Exception as e:
        st.error("region", f"{os.path.basename(path)}: {type(e).__name__}: {e}", 0, 0, keep_log)
    st.unnamed.update(UNNAMED_ENTRIES)
    st.unnamed_samples.update(UNNAMED_SAMPLES)
    UNNAMED_ENTRIES.clear()
    UNNAMED_SAMPLES.clear()
    return out, unknown, st, found


# Rough DataVersion -> release mapping, for the diagnostics report.
_DV_RELEASES = [(1519, "1.13"), (1952, "1.14"), (2225, "1.15"), (2566, "1.16"), (2724, "1.17"),
                (2860, "1.18"), (3105, "1.19"), (3463, "1.20"), (3953, "1.21+ / 26.x"),
                (5023, "26.3"), (5116, "26.4")]


def dv_label(dv):
    if not dv:
        return "no DataVersion"
    name = "pre-1.13"
    for v, n in _DV_RELEASES:
        if dv >= v:
            name = n
    return f"{dv} (~{name})"


def print_diagnostics(st, files_count, rendered):
    print("\n=== Diagnostics ===")
    print("Chunk compression:", ", ".join(f"{k}={v:,}" for k, v in st.compression.most_common()))
    if st.dv_ok:
        print("Rendered chunks by DataVersion:")
        for dv, n in sorted(st.dv_ok.items()):
            print(f"  {dv_label(dv):24s} {n:,}")
    if st.pending:
        print(f"  {st.pending:,} of these are waiting for Minecraft to finish upgrading them "
              "(normal after an update; their blocks are complete)")
    if st.dv_err:
        print("Failed-to-render chunks by DataVersion:")
        for dv, n in sorted(st.dv_err.items()):
            print(f"  {dv_label(dv):24s} {n:,}")
    if st.skipped:
        print("Skipped (not errors):")
        for reason, n in st.skipped.most_common():
            print(f"  {n:>8,}  {reason}")
    if st.unnamed:
        print("WARNING: palette entries with no block name (drawn as air - please report):")
        for key, n in st.unnamed.most_common(5):
            print(f"  {n:>8,}  keys {list(key)}  e.g. {st.unnamed_samples[key]}")
    if st.errors:
        print("Errors, grouped by cause:")
        for (stage, _), n in st.errors.most_common():
            key = (stage, _)
            print(f"  {n:>8,}  [{stage}] {st.samples[key][0][2]}")
            ex = "; ".join(f"chunk {cx},{cz} = block {cx * 16},{cz * 16}"
                           for cx, cz, _m in st.samples[key])
            print(f"            e.g. {ex}")
            x0, z0, x1, z1 = st.extents[key]
            print(f"            all within blocks X {x0 * 16}..{x1 * 16 + 15}, "
                  f"Z {z0 * 16}..{z1 * 16 + 15}")
    print("Tip: run with --debug-chunk X Z (block coords from F3) on a failing spot for a full dump.")


# --------------------------------------------------------------------------------------
# World-level helpers
# --------------------------------------------------------------------------------------

DIM_DIRS = {
    "overworld": ["region", "dimensions/minecraft/overworld/region"],
    "nether": ["DIM-1/region", "dimensions/minecraft/the_nether/region"],
    "end": ["DIM1/region", "dimensions/minecraft/the_end/region"],
}
DIM_IDS = {"overworld": ("minecraft:overworld", 0), "nether": ("minecraft:the_nether", -1),
           "end": ("minecraft:the_end", 1)}


def find_region_dir(world, dim):
    if any(_REGION_RE.match(f) for f in os.listdir(world)):
        return world  # pointed straight at a region folder
    for rel in DIM_DIRS[dim]:
        p = os.path.join(world, rel)
        if os.path.isdir(p):
            return p
    return None


def find_level_dat(start):
    """level.dat in the given folder or up to 5 parents (so a region folder works too)."""
    p = start
    for _ in range(6):
        cand = os.path.join(p, "level.dat")
        if os.path.isfile(cand):
            return cand
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return None


def read_markers(world, dim):
    """Spawn point and singleplayer player position from level.dat, if present."""
    markers = []
    path = find_level_dat(world)
    if not path:
        return markers
    try:
        with gzip.open(path, "rb") as f:
            data = read_nbt(memoryview(f.read())).get("Data", {})
    except Exception:
        return markers
    if dim == "overworld":
        if "SpawnX" in data:
            markers.append(("Spawn", data["SpawnX"], data["SpawnZ"], (220, 40, 40)))
        elif isinstance(data.get("spawn"), dict) and data["spawn"].get("pos") is not None:
            pos = data["spawn"]["pos"]
            markers.append(("Spawn", int(pos[0]), int(pos[2]), (220, 40, 40)))
    player = data.get("Player")
    if isinstance(player, dict) and player.get("Pos"):
        pdim = player.get("Dimension", "minecraft:overworld")
        if pdim in DIM_IDS[dim]:
            pos = player["Pos"]
            markers.append(("Player", int(pos[0] // 1), int(pos[2] // 1), (40, 90, 230)))
    return markers


# --------------------------------------------------------------------------------------
# Block finder
# --------------------------------------------------------------------------------------

def block_family(name):
    """Treat stone/deepslate variants of an ore as one block for vein grouping."""
    return name[10:] if name.startswith("deepslate_") else name


# The 13 "forward" neighbours of a block in a 3x3x3 cube; checking only these still
# visits every touching pair once (the other 13 are covered from the other side).
_FWD = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)]


def group_veins(names, xyz):
    """
    Group blocks into veins: same block family, touching on a face, edge or corner.
    Returns an int array of vein ids (0..n-1), one per block.
    """
    n = len(xyz)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    fam = [block_family(nm) for nm in names]
    index = {}
    pts = xyz.tolist()
    for i, (x, y, z) in enumerate(pts):
        index[(x, y, z)] = i
    for i, (x, y, z) in enumerate(pts):
        for dx, dy, dz in _FWD:
            j = index.get((x + dx, y + dy, z + dz))
            if j is not None and fam[j] == fam[i]:
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[rj] = ri
    roots = np.fromiter((root(i) for i in range(n)), dtype=np.int64, count=n)
    _, vein = np.unique(roots, return_inverse=True)
    return vein


def summarize_finds(found, near, radius):
    """
    Combine per-chunk hits, apply --near/--radius, group into veins.
    Returns (blocks, veins): blocks = list of (x, y, z, name, vein_no),
    veins = list of dicts sorted by distance (with --near) or by size.
    """
    if not found:
        return [], []
    names = []
    for name, arr in found:
        names.extend([name] * len(arr))
    xyz = np.concatenate([arr for _, arr in found])
    if near is not None:
        d = np.hypot(xyz[:, 0] - near[0], xyz[:, 2] - near[1])
        if radius is not None:
            keep = d <= radius
            xyz = xyz[keep]
            names = [nm for nm, k in zip(names, keep) if k]
    if not len(xyz):
        return [], []
    vein = group_veins(names, xyz)
    veins = []
    order = np.argsort(vein, kind="stable")
    bounds = np.flatnonzero(np.diff(vein[order])) + 1
    for members in np.split(order, bounds):
        pts = xyz[members]
        c = pts.mean(axis=0)
        # Report a real ore block (nearest the vein's centre), so the spot is diggable.
        rep_i = members[np.argmin(((pts - c) ** 2).sum(axis=1))]
        counts = Counter(names[i] for i in members)
        v = {
            "block": "+".join(sorted(counts)),
            "count": len(members),
            "x": int(xyz[rep_i, 0]), "y": int(xyz[rep_i, 1]), "z": int(xyz[rep_i, 2]),
            "min_y": int(pts[:, 1].min()), "max_y": int(pts[:, 1].max()),
            "members": members,
        }
        if near is not None:
            v["distance"] = round(float(np.hypot(v["x"] - near[0], v["z"] - near[1])), 1)
        veins.append(v)
    if near is not None:
        veins.sort(key=lambda v: (v["distance"], -v["count"]))
    else:
        veins.sort(key=lambda v: (-v["count"], v["x"], v["z"]))
    vein_no = np.empty(len(xyz), dtype=np.int64)
    for n, v in enumerate(veins, 1):
        v["vein"] = n
        vein_no[v.pop("members")] = n
    blocks = [(int(x), int(y), int(z), names[i], int(vein_no[i]))
              for i, (x, y, z) in enumerate(xyz.tolist())]
    blocks.sort(key=lambda b: (b[4], b[1], b[0], b[2]))
    return blocks, veins


def write_finds(path, blocks, veins, every_block, near):
    dist = near is not None
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if every_block:
            w.writerow(["vein", "block", "x", "y", "z"])
            for x, y, z, name, v in blocks:
                w.writerow([v, name, x, y, z])
        else:
            w.writerow(["vein", "block", "count", "x", "y", "z", "min_y", "max_y"]
                       + (["distance"] if dist else []))
            for v in veins:
                w.writerow([v["vein"], v["block"], v["count"], v["x"], v["y"], v["z"],
                            v["min_y"], v["max_y"]] + ([v["distance"]] if dist else []))


def print_finds(blocks, veins, near, out_path, top=10):
    if not veins:
        print("\nFind: no matching blocks.")
        return
    totals = Counter(b[3] for b in blocks)
    print(f"\nFind: {len(blocks):,} block(s) in {len(veins):,} vein(s) -> {out_path}")
    for name, n in totals.most_common():
        print(f"  {name:30s} {n:,}")
    label = "Nearest" if near is not None else "Largest"
    print(f"{label} {min(top, len(veins))} vein(s):")
    for v in veins[:top]:
        extra = f", {v['distance']:,.0f} blocks away" if near is not None else ""
        print(f"  #{v['vein']:<5} {v['count']:>3} x {v['block']:28s} at {v['x']}, {v['y']}, {v['z']}"
              f"  (Y {v['min_y']}..{v['max_y']}{extra})")


def debug_chunk(region_dir, bx, bz, opts):
    """Print everything we can learn about one chunk and save its bytes for inspection."""
    cx, cz = bx >> 4, bz >> 4
    rx, rz = cx >> 5, cz >> 5
    path = os.path.join(region_dir, f"r.{rx}.{rz}.mca")
    print(f"Block {bx},{bz} -> chunk {cx},{cz} -> {path}")
    if not os.path.isfile(path):
        print("  Region file does not exist (never generated).")
        return
    print(f"  Region file size: {os.path.getsize(path):,} bytes")
    loc = locate_chunk(path, cx, cz)
    if loc is None:
        print("  Chunk is not present in the region file (never generated).")
        return
    data, start, length, ctype, sectors = loc
    print(f"  Header: offset {start:,}, {sectors} sector(s), length {length}, "
          f"compression byte {ctype} ({COMPRESSION_NAMES.get((ctype or 0) & 0x7F, '?')}"
          f"{', external .mcc' if ctype and ctype & 0x80 else ''})")
    try:
        ctype, payload = read_chunk_payload(path, data, cx, cz)
    except ChunkError as e:
        print(f"  FAILED reading payload: {e.message}")
        return
    base = f"chunk_{cx}_{cz}"
    print(f"  First bytes of payload: {bytes(payload[:16]).hex(' ')}")
    try:
        raw = _decompress(ctype, payload)
    except Exception:
        with open(base + ".compressed", "wb") as f:
            f.write(payload)
        print("  FAILED decompressing:")
        traceback.print_exc()
        print(f"  Saved compressed bytes to {base}.compressed")
        return
    with open(base + ".nbt", "wb") as f:
        f.write(raw)
    print(f"  Decompressed {len(raw):,} bytes -> saved to {base}.nbt")
    try:
        root = read_nbt(memoryview(raw))
    except Exception:
        print("  FAILED parsing NBT:")
        traceback.print_exc()
        return
    level = root["Level"] if "Level" in root else root
    print(f"  DataVersion: {dv_label(root.get('DataVersion', 0))}")
    print(f"  Layout: {'old (Level wrapper)' if 'Level' in root else 'new (1.18+)'}")
    status, pending = chunk_status(level)
    print(f"  Status: {level.get('Status', level.get('status'))!r}"
          + (f" -> treated as '{status}' (waiting for an upgrade)" if pending else ""))
    print(f"  Top-level keys: {sorted(root.keys())}")
    if "Level" in root:
        print(f"  Level keys: {sorted(level.keys())}")
    secs = level.get("sections") or level.get("Sections") or []
    print(f"  Sections: {len(secs)}")

    def _pal(x):
        return (x.get("block_states") or {}).get("palette") or x.get("Palette") or []
    top_mixed = max((x.get("Y") for x in secs if len(_pal(x)) > 1), default=None)
    for s in secs:
        if "block_states" in s:
            pal, d = s["block_states"].get("palette"), s["block_states"].get("data")
        else:
            pal, d = s.get("Palette"), s.get("BlockStates")
        if not pal:
            print(f"    Y={s.get('Y')}: no palette (keys {sorted(s.keys())})")
            continue
        bits = max(4, (len(pal) - 1).bit_length())
        exp = 0 if len(pal) == 1 else (4096 + 64 // bits - 1) // (64 // bits)
        names = [palette_name(p) for p in pal]
        if pal and not isinstance(pal[0], dict):
            print(f"    (Y={s.get('Y')} palette entries are {type(pal[0]).__name__}, e.g. {pal[0]!r})")
        dlen = 0 if d is None else len(d)
        flag = "" if len(pal) == 1 or dlen in (exp, (4096 * bits + 63) // 64) else "  <-- unexpected length"
        if len(pal) > 1 and dlen:
            raw_idx = unpack_indices(d, len(pal), root.get("DataVersion", 0) < 2529, clamp=False)
            bad = int((raw_idx >= len(pal)).sum())
            if bad:
                flag += f"  <-- {bad} of 4096 indices exceed palette (max {int(raw_idx.max())})"
        print(f"    Y={s.get('Y'):>3}: palette {len(pal):>3}, data longs {dlen:>4} (expect {exp})"
              f"{flag}  e.g. {', '.join(names[:5])}")
        if len(pal) > 1 and s.get("Y") == top_mixed:
            print(f"      raw palette entries (first 8): {list(pal[:8])!r}")
        comp = [p for p in pal if isinstance(p, dict)]
        if comp and s.get("Y") == top_mixed:
            print(f"      compound entries ({len(comp)}), first 3: {comp[:3]!r}")
    try:
        dopts = dict(opts, _debug={})
        r = render_chunk(root, dopts, Counter())
        print(f"  Render: {'skipped - ' + r if isinstance(r, str) else 'OK'}")
        surf = dopts["_debug"].get("surface")
        if surf:
            print("  Surface blocks the map shows for this chunk (of 256 columns):")
            for name, n in surf.most_common(15):
                rgb, known = block_color(name)
                tag = "" if known else "   <-- no color mapping, drawn as default gray"
                print(f"    {n:>4}  {name:30s} rgb{rgb}{tag}")
    except Exception:
        print("  Render FAILED:")
        traceback.print_exc()


# Rows processed at a time when shading and blending the map (limits memory use).
BAND_ROWS = 256


def count_chunks(paths):
    """Chunks stored in the region files, from their headers alone (reads 4 KB per file)."""
    total = 0
    for path in paths:
        with open(path, "rb") as f:
            head = f.read(4096)
        if len(head) == 4096:
            total += int(np.count_nonzero(np.frombuffer(head, dtype=">u4")))
    return total


def duration(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


class Progress:
    """
    Progress while reading chunks. Redraws one line in a terminal. In a log file (Jenkins) it
    prints a new line at every 5%, and at least every 30 seconds.
    """

    def __init__(self, total):
        self.total, self.start = total, time.time()
        self.tty = sys.stdout.isatty()
        self.last_time, self.last_step = self.start, 0

    def update(self, done, failed, extra=""):
        now = time.time()
        frac = min(done / self.total, 1.0) if self.total else 1.0
        step = int(frac * 20)
        if not self.tty and step == self.last_step and now - self.last_time < 30:
            return
        self.last_time, self.last_step = now, step
        spent = now - self.start
        line = f"  Chunk {done:,}/{self.total:,} ({frac:.0%}), {duration(spent)} elapsed"
        if 0 < frac < 1:
            line += f", about {duration(spent / frac - spent)} left"
        if failed:
            line += f", {failed:,} FAILED"
        line += extra
        print("\r" + line.ljust(100) if self.tty else line, end="" if self.tty else "\n", flush=True)


def parse_color(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4)) + (255,)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Render a map of the explored terrain in a "
                                             "Minecraft Java Edition world.")
    ap.add_argument("world", help="World folder (the one containing level.dat), or a region folder")
    ap.add_argument("-o", "--output", default=None, help="Output PNG (default: <world>_<dim>.png)")
    ap.add_argument("-d", "--dimension", choices=["overworld", "nether", "end"], default="overworld")
    ap.add_argument("--bounds", nargs=4, type=int, metavar=("X1", "Z1", "X2", "Z2"),
                    help="Only render this block-coordinate rectangle")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Pixels per block (e.g. 0.5 to halve the size, 2 to double)")
    ap.add_argument("--grid", type=int, default=0, metavar="N",
                    help="Draw a labeled grid every N blocks (e.g. 512)")
    ap.add_argument("--ceiling", type=int, default=None,
                    help="Ignore blocks above this Y (default: 120 in the Nether)")
    ap.add_argument("--no-shade", action="store_true", help="Disable hill shading")
    ap.add_argument("--no-markers", action="store_true", help="Don't draw spawn/player markers")
    ap.add_argument("--background", default=None, metavar="#RRGGBB",
                    help="Fill unexplored area with a color instead of transparency")
    ap.add_argument("--include-partial", action="store_true",
                    help="Include chunks that are only partially generated (beyond explored edge)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--list-unknown", action="store_true",
                    help="Print blocks that had no color mapping (so you can add them)")
    ap.add_argument("--diagnostics", action="store_true",
                    help="Always print the diagnostics report (it prints automatically on errors)")
    ap.add_argument("--error-log", metavar="FILE",
                    help="Write every unreadable chunk and the reason to this file")
    ap.add_argument("--debug-chunk", nargs=2, type=int, metavar=("X", "Z"),
                    help="Dump details for the chunk at block X Z (from F3) and exit")
    ap.add_argument("--rails", choices=["surface", "all", "none"], default="surface",
                    help="surface: draw rails that are the top block (default); all: also draw "
                         "rails in tunnels, under roofs or underwater; none: hide rails")
    ap.add_argument("--rail-min-y", type=int, metavar="Y",
                    help="With --rails all: ignore rails below this Y (e.g. 40 to skip "
                         "abandoned mineshafts)")
    ap.add_argument("--buried-rail-color", default=None, metavar="#RRGGBB",
                    help="With --rails all: color for covered rails (default: same as rails)")
    ap.add_argument("--info-json", metavar="FILE",
                    help="Also write details about the map (size, world coordinates of the "
                         "top-left pixel, chunk counts, markers) to this JSON file")
    fg = ap.add_argument_group("finding blocks")
    fg.add_argument("--find", metavar="BLOCKS",
                    help="Comma-separated block names to locate, wildcards allowed, "
                         "e.g. diamond_ore,deepslate_diamond_ore or '*diamond_ore'")
    fg.add_argument("--find-out", metavar="FILE",
                    help="CSV to write results to (default: <world>_<dim>_found.csv)")
    fg.add_argument("--every-block", action="store_true",
                    help="CSV lists every matching block instead of one row per vein")
    fg.add_argument("--near", nargs=2, type=int, metavar=("X", "Z"),
                    help="Sort results by horizontal distance from this point")
    fg.add_argument("--radius", type=int, metavar="R",
                    help="With --near: only keep results within R blocks")
    fg.add_argument("--min-y", type=int, help="Only find blocks at or above this Y")
    fg.add_argument("--max-y", type=int, help="Only find blocks at or below this Y")
    fg.add_argument("--find-only", action="store_true",
                    help="Just write the CSV; skip rendering the map")
    fg.add_argument("--no-find-markers", action="store_true",
                    help="Don't mark found veins on the map")
    fg.add_argument("--find-color", default="#00E5FF", metavar="#RRGGBB",
                    help="Marker color for found veins (default cyan)")
    args = ap.parse_args()
    if args.radius is not None and args.near is None:
        ap.error("--radius needs --near X Z")
    if (args.find_only or args.every_block or args.near) and not args.find:
        ap.error("--find-only, --every-block and --near need --find")

    world = os.path.abspath(os.path.expanduser(os.path.expandvars(args.world)))
    if not os.path.isdir(world):
        sys.exit(f"Not a folder: {world}")
    region_dir = find_region_dir(world, args.dimension)
    if not region_dir:
        sys.exit(f"No region folder found for the {args.dimension} in {world}")

    nether = args.dimension == "nether"
    opts = {
        "include_partial": args.include_partial,
        "ceiling": args.ceiling if args.ceiling is not None else (120 if nether else None),
        "need_air_above": nether,
        "chunk_bounds": None,
        "keep_log": bool(args.error_log),
        "find": None,
        "find_only": False,
        "rails": args.rails,
        "rail_min_y": args.rail_min_y,
    }
    if args.buried_rail_color:
        opts["buried_rail_rgb"] = parse_color(args.buried_rail_color)[:3]
    if (args.rail_min_y is not None or args.buried_rail_color) and args.rails != "all":
        ap.error("--rail-min-y and --buried-rail-color need --rails all")
    if args.find:
        pats = [p.strip().lower().split(":", 1)[-1] for p in args.find.split(",") if p.strip()]
        if not pats:
            ap.error("--find needs at least one block name")
        opts["find"] = pats
        opts["find_only"] = args.find_only
        opts["find_y"] = (args.min_y, args.max_y)
    if args.debug_chunk:
        debug_chunk(region_dir, args.debug_chunk[0], args.debug_chunk[1], opts)
        return
    if args.bounds:
        x1, z1, x2, z2 = args.bounds
        x1, x2 = sorted((x1, x2))
        z1, z2 = sorted((z1, z2))
        opts["chunk_bounds"] = (x1 >> 4, z1 >> 4, x2 >> 4, z2 >> 4)
    elif args.find_only and args.radius is not None:
        # No map to draw, so only read the chunks inside the search radius.
        nx, nz, r = args.near[0], args.near[1], args.radius
        opts["chunk_bounds"] = ((nx - r) >> 4, (nz - r) >> 4, (nx + r) >> 4, (nz + r) >> 4)

    files = []
    for f in os.listdir(region_dir):
        m = _REGION_RE.match(f)
        if not m:
            continue
        if opts["chunk_bounds"]:
            rx, rz = int(m.group(1)), int(m.group(2))
            cx0, cz0, cx1, cz1 = opts["chunk_bounds"]
            if rx * 32 + 31 < cx0 or rx * 32 > cx1 or rz * 32 + 31 < cz0 or rz * 32 > cz1:
                continue
        files.append(os.path.join(region_dir, f))
    if not files:
        sys.exit("No region files to render.")

    t0 = time.time()
    total = count_chunks(files)  # with --bounds this includes chunks just outside them

    def log(msg):
        print(f"[{duration(time.time() - t0)}] {msg}", flush=True)

    print(f"Reading {total:,} chunks in {len(files)} region file(s) from {region_dir} "
          f"using {args.workers} worker(s)...", flush=True)
    if _lz4block is None:
        print("(lz4 package not installed - LZ4 chunks will use the slower built-in decoder)")
    chunks, unknown, stats, found = [], Counter(), Stats(), []
    progress, done = Progress(total), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_region, f, opts): f for f in files}
        for fut in as_completed(futs):
            c, u, st, fnd = fut.result()
            chunks.extend(c)
            unknown.update(u)
            stats.merge(st)
            found.extend(fnd)
            hits = sum(len(a) for _, a in found)
            done += count_chunks([futs.pop(fut)])
            progress.update(done, stats.error_count,
                            f", {hits:,} matching block(s)" if args.find else "")
    if progress.tty:
        print()
    if not args.find_only:
        skipped = sum(stats.skipped.values())
        log(f"Read {len(chunks) + skipped + stats.error_count:,} chunks: {len(chunks):,} rendered, "
            f"{skipped:,} skipped normally (e.g. not fully generated), {stats.error_count:,} failed")
    veins = []
    base = os.path.basename(world.rstrip(os.sep))
    if base == "region":  # pointed at a region folder: name outputs after the world folder
        lvl = find_level_dat(world)
        base = os.path.basename(os.path.dirname(lvl)) if lvl else base
    if args.find:
        blocks, veins = summarize_finds(found, args.near, args.radius)
        del found
        find_out = args.find_out or f"{base}_{args.dimension}_found.csv"
        write_finds(find_out, blocks, veins, args.every_block, args.near)
        print_finds(blocks, veins, args.near, find_out)
        del blocks
        if args.find_only:
            if stats.error_count:
                print_diagnostics(stats, len(files), 0)
            print(f"Done in {time.time() - t0:.1f}s")
            return
    errors = stats.error_count
    if args.error_log:
        with open(args.error_log, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(stats.log)) + ("\n" if stats.log else ""))
        print(f"Wrote {len(stats.log):,} error line(s) to {args.error_log}")
    if errors or stats.unnamed or args.diagnostics or not chunks:
        print_diagnostics(stats, len(files), len(chunks))
    if not chunks:
        sys.exit("No explored chunks found (try --include-partial).")

    # ---- assemble ----
    min_cx = min(c[0] for c in chunks)
    min_cz = min(c[1] for c in chunks)
    max_cx = max(c[0] for c in chunks)
    max_cz = max(c[1] for c in chunks)
    W, Hh = (max_cx - min_cx + 1) * 16, (max_cz - min_cz + 1) * 16
    px = W * Hh
    if px > 600_000_000:
        sys.exit(f"Map would be {W}x{Hh} pixels; use --bounds to render a smaller area.")
    # A full-world map is 100+ million pixels, so everything below works in place or in bands
    # of rows. Whole-map float arrays would need several GB of RAM.
    chunk_count = len(chunks)
    log(f"Assembling a {W:,} x {Hh:,} block map...")
    rgba = np.zeros((Hh, W, 4), dtype=np.uint8)
    height = np.zeros((Hh, W), dtype=np.int16)
    water = np.zeros((Hh, W), dtype=bool)
    while chunks:  # pop, so each chunk's memory is freed as it's copied
        cx, cz, c_rgb, c_h, c_v, c_w = chunks.pop()
        x, z = (cx - min_cx) * 16, (cz - min_cz) * 16
        rgba[z:z + 16, x:x + 16, :3] = c_rgb
        rgba[z:z + 16, x:x + 16, 3] = np.where(c_v, 255, 0)
        height[z:z + 16, x:x + 16] = c_h
        water[z:z + 16, x:x + 16] = c_w
    origin_x, origin_z = min_cx * 16, min_cz * 16

    # ---- hill shading: light from the north-west, like in-game maps ----
    if not args.no_shade:
        log("Shading hills...")
        for row0 in range(0, Hh, BAND_ROWS):
            row1 = min(row0 + BAND_ROWS, Hh)
            first = max(row0, 1)  # the top row and left column have no north-west neighbor
            if first >= row1 or W < 2:
                continue
            both = (rgba[first:row1, 1:, 3] > 0) & (rgba[first - 1:row1 - 1, :-1, 3] > 0)
            dh = height[first:row1, 1:].astype(np.float32) - height[first - 1:row1 - 1, :-1]
            f = np.clip(1.0 + np.where(both, dh, 0) * 0.06, 0.65, 1.3)
            f[water[first:row1, 1:]] = 1.0
            rgba[first:row1, 1:, :3] = np.clip(
                rgba[first:row1, 1:, :3].astype(np.float32) * f[..., None], 0, 255).astype(np.uint8)
    del height, water

    # ---- crop to requested bounds ----
    if args.bounds:
        bx1, bz1 = max(x1 - origin_x, 0), max(z1 - origin_z, 0)
        bx2, bz2 = min(x2 - origin_x + 1, W), min(z2 - origin_z + 1, Hh)
        rgba = rgba[bz1:bz2, bx1:bx2].copy()
        origin_x += bx1
        origin_z += bz1

    # copy(): otherwise the image keeps rgba's memory alive and copies it anyway when drawn on
    img = Image.fromarray(rgba).copy()  # 4 x uint8 = RGBA
    del rgba

    if args.scale != 1.0:
        size = (max(1, round(img.width * args.scale)), max(1, round(img.height * args.scale)))
        img = img.resize(size, Image.NEAREST if args.scale > 1 else Image.BOX)
    s = args.scale

    if args.background:
        bg = Image.new("RGBA", img.size, parse_color(args.background))
        img = Image.alpha_composite(bg, img)

    def to_px(bx, bz):
        return (bx - origin_x) * s, (bz - origin_z) * s

    log("Drawing markers...")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if args.grid and args.grid > 0:
        g = args.grid
        x_world_max = origin_x + img.width / s
        z_world_max = origin_z + img.height / s
        gx = (origin_x // g + 1) * g if origin_x % g else origin_x
        while gx < x_world_max:
            X, _ = to_px(gx, 0)
            draw.line([(X, 0), (X, img.height)], fill=(0, 0, 0, 90), width=1)
            draw.text((X + 3, 3), f"x={gx}", fill=(0, 0, 0, 200))
            gx += g
        gz = (origin_z // g + 1) * g if origin_z % g else origin_z
        while gz < z_world_max:
            _, Z = to_px(0, gz)
            draw.line([(0, Z), (img.width, Z)], fill=(0, 0, 0, 90), width=1)
            draw.text((3, Z + 3), f"z={gz}", fill=(0, 0, 0, 200))
            gz += g
    if veins and not args.no_find_markers:
        fc = parse_color(args.find_color)
        r = max(2, int(3 * min(max(s, 0.5), 2)))
        for v in reversed(veins):  # nearest/largest drawn last, on top
            X, Z = to_px(v["x"] + 0.5, v["z"] + 0.5)
            if 0 <= X < img.width and 0 <= Z < img.height:
                draw.ellipse([X - r, Z - r, X + r, Z + r], fill=fc, outline=(0, 0, 0, 255))
        if args.near:
            X, Z = to_px(args.near[0] + 0.5, args.near[1] + 0.5)
            draw.line([(X - 8, Z), (X + 8, Z)], fill=(255, 255, 255, 255), width=3)
            draw.line([(X, Z - 8), (X, Z + 8)], fill=(255, 255, 255, 255), width=3)
            if args.radius:
                R = args.radius * s
                draw.ellipse([X - R, Z - R, X + R, Z + R], outline=(255, 255, 255, 200), width=2)
    markers = [] if args.no_markers else read_markers(world, args.dimension)
    for label, mx, mz, color in markers:
        X, Z = to_px(mx + 0.5, mz + 0.5)
        if not (0 <= X < img.width and 0 <= Z < img.height):
            continue
        r = max(4, int(5 * min(s, 2)))
        draw.ellipse([X - r, Z - r, X + r, Z + r], fill=color + (255,), outline=(255, 255, 255, 255),
                     width=2)
        draw.text((X + r + 3, Z - 6), f"{label} ({mx}, {mz})", fill=(255, 255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0, 255))
    for top in range(0, img.height, BAND_ROWS):  # blend in place, a band at a time
        band = (0, top, img.width, min(top + BAND_ROWS, img.height))
        img.alpha_composite(overlay.crop(band), (0, top))
    del overlay

    out = args.output or f"{base}_{args.dimension}.png"
    log("Saving the PNG (can take a while for a large map)...")
    img.save(out, optimize=False)
    print(f"Saved {out}  ({img.width}x{img.height} px, {time.time() - t0:.1f}s)")
    print(f"Top-left pixel = block X {origin_x}, Z {origin_z}; {s:g} pixel(s) per block.")
    if args.info_json:
        info = {
            "format": 1,
            "image": os.path.basename(out),
            "dimension": args.dimension,
            "width": img.width,
            "height": img.height,
            "origin_x": origin_x,  # block coordinates of the top-left pixel
            "origin_z": origin_z,
            "pixels_per_block": s,
            "regions": len(files),
            "chunks": chunk_count,
            "unreadable_chunks": errors,
            "markers": [{"label": label, "x": mx, "z": mz} for label, mx, mz, _ in markers],
        }
        with open(args.info_json, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
            f.write("\n")
    if errors:
        # The Jenkins pipeline reads this line.
        print(f"Skipped {errors} unreadable chunk(s). They are blank on the map; "
              "the reasons are in the diagnostics above.")
    if args.list_unknown and unknown:
        print("\nBlocks drawn with the default gray (add them to COLORS):")
        for name, n in unknown.most_common(40):
            print(f"  {name:40s} {n}")


if __name__ == "__main__":
    main()
