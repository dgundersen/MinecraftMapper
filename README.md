# MinecraftMapper
Minecraft world map generator.

```
pip install -r requirements.txt
python mcmap.py <world or region folder> -o overworld.png
```

A full map of a large world (about 9,600 x 12,300 blocks) needs roughly 1.4 GB of RAM.
Use `--workers N` to limit how many CPU cores it uses.

## When chunks are missing

Chunks that are only partly generated (the edge of the explored area) are left out on purpose. Anything
else that can't be drawn is counted as a failure and reported with its location and the reason, including
chunks whose format isn't recognized, which usually means a Minecraft update changed it.

| Option | Meaning |
| --- | --- |
| `--diagnostics` | Always print the report: chunks by game version, what was skipped and why, failures |
| `--error-log FILE` | Write every failed chunk and the reason to a file |
| `--debug-chunk X Z` | Dump everything about the chunk at those block coordinates (from F3) |

## Map details as JSON

`--info-json FILE` also writes the map's size, scale, chunk counts, markers and the block
coordinates of its top-left pixel (`origin_x`, `origin_z`). The top-left corner moves as the world is
explored, so anything comparing two maps needs those to line them up.

## Rails

Rails are drawn on the map (silver lines, with powered rails in gold and detector/activator rails in red).

| Option | Meaning |
| --- | --- |
| `--rails surface` | Default. Draw rails that are the top block in their column |
| `--rails all` | Also draw covered rails: tunnels, under roofs or leaves, underwater |
| `--rail-min-y Y` | With `--rails all`, ignore rails below Y (abandoned mineshafts are full of rails) |
| `--buried-rail-color #RRGGBB` | With `--rails all`, a separate color for covered rails |
| `--rails none` | Hide rails |

Rail lines are one block wide, so they're clearest at `--scale 1` or higher; at smaller
scales they get averaged with the terrain around them.

## Finding blocks

`--find` lists the location of specific blocks (ores, spawners, chests and so on) in every
chunk that has finished ore/feature generation. Results are grouped into veins (touching
blocks of the same type, with stone and deepslate variants counted together) and written
to a CSV. Found veins are also marked on the map unless `--find-only` is used.

```
# Diamonds within 500 blocks of your base, nearest first, CSV only
python mcmap.py <world or region folder> --find diamond_ore,deepslate_diamond_ore --near 120 -340 --radius 500 --find-only

# Same, using a wildcard, and mark them on the map
python mcmap.py <world> --find "*diamond_ore" --near 120 -340 --radius 500

# Ancient debris in the Nether, one CSV row per block
python mcmap.py <world> -d nether --find ancient_debris --near 0 0 --every-block
```

| Option | Meaning |
| --- | --- |
| `--find BLOCKS` | Comma-separated block names; `*` and `?` wildcards allowed |
| `--find-out FILE` | CSV path (default `<world>_<dimension>_found.csv`) |
| `--every-block` | One CSV row per block instead of per vein |
| `--near X Z` | Sort by horizontal distance from this point |
| `--radius R` | With `--near`, keep only results within R blocks |
| `--min-y` / `--max-y` | Limit the height range searched |
| `--find-only` | Skip rendering the map (with `--radius`, only nearby chunks are read) |
| `--no-find-markers` / `--find-color` | Turn off or recolor the map markers |

Each vein row's `x, y, z` is a real ore block near the middle of the vein, so you can go
straight to it.
