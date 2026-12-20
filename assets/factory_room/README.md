# Factory room (`08_factory_v06.usdz`)

This directory contains a compact, MuJoCo-friendly extraction of the Factory
Floor workcell from the **ESEnv-2k** dataset (EmbodiedSmith Lab), environment
`08_factory` variant `v06` (`envs/08_factory/08_factory_v06.usdz`). The original 99 MB
source asset is **not** included in this repository; only the compact MuJoCo
conversion, two HD maps, and selected visual extras used by the G2 variant
are.

![Factory room preview](room_preview.png)

## What was extracted

From `/World/RetainedBay`:

- `Room` — floor, 9 wall pieces, ceiling
- `Layout` — 26 fixed layout children (racks, assembly benches, handoff
  table, material cart, kit boxes, empty boxes, uncertain box and their
  contents). The 5 small `EXLabel` planes that reference `/Labels/` are
  deliberately excluded.
- `VisualArchitecture/Window0` — north window frames and glass. The room
  wall has a 7.0 m × 1.2 m opening; without this window the extraction would
  show a black hole.

The room is recentered so the interior spans about x[-4.12, 4.12],
y[-3.62, 3.62], z[0, 2.88] m; the floor top is z=0.

The compact room itself excludes the **entire factory hall** (`/World/Room`,
`Production`, `Structure`, `Stores`, `FactoryYard`, ...), randomized props
(`/World/DomainRandomization`), and most other RetainedBay visual sections.
Selected props from `RichnessPreview`, `VisualAccents`, `UpgradeStock` and
`Labels` are re-added to the G2 variant through [`extras/`](extras) (see below).
`VisualDelivery` (the large stock/lighting section), `OfficeRefresh`,
`ShellPBR`, source lights and the remaining architecture are still excluded.

## Assets

- 10 OBJ meshes, **2,342 triangles** total:
  - `room_shell.obj`, `room_ceiling.obj`
  - `layout_wood/metal/steel/worktop/red/white.obj`
  - `window_frame.obj`, `window_glass.obj`
- 2 PNG textures, downscaled from the source 2048² maps:
  - `textures/room_concrete.png` (1024², floor + walls, sRGB albedo only)
  - `textures/room_ceiling.png` (512², ceiling)
- Normal/roughness/ORM maps are omitted; MuJoCo's material model used here
  does not consume them. Window glass preserves its 0.035 opacity so the
  scene skybox is visible through the north window.
- HD fallback maps used by the G2 variant:
  - `textures/room_concrete_hd.png` (2048², 9.0 MB)
  - `textures/room_ceiling_hd.png` (2048², 2.3 MB)
- Source USDZ: 99 MB; compact data: about 3.8 MB; HD maps add about 11 MB; extras add about 15 MB.
- `room_stats.json` records the extraction counts and recenter offset.

## Selected visual extras

The G2 factory scene also adds back selected assets that the compact room
omitted:

- `RichnessPreview` — toolbox, hammer, screwdriver (3 meshes, 18,114 triangles)
- `VisualAccents` — screwdriver, open-end wrench (2 meshes, 19,462 triangles)
- `UpgradeStock` — storage boxes (6 meshes, 11,568 triangles)
- `Labels` — 13 label planes using the source label textures (26 triangles)
- Total: 24 material groups, 49,170 triangles, 19 albedo textures; about 15 MB
  in `extras/`.

These are visual-only (`contype=0`), like the rest of the room furniture.
Extraction is reproducible with:

```bash
unzip 08_factory_v06.usdz -d /tmp/factory_usd
.venv/bin/python tools/extract_factory_extras.py --usd-root /tmp/factory_usd
```

(`usd-core` is required for this extraction; install it with
`uv pip install --python .venv/bin/python usd-core` or use the `[extract]`
extra.) The much larger `VisualDelivery/Stock` section (84 items, about 617k
triangles) is intentionally not included to avoid blowing up the repository;
it can be selectively extracted if needed.

## View

From the `g2_mujoco/` directory:

```bash
.venv/bin/mjpython -m mujoco.viewer --mjcf=assets/factory_room/room_scene.xml   # macOS
# Linux: .venv/bin/python -m mujoco.viewer --mjcf=assets/factory_room/room_scene.xml
```

`room_scene.xml` is a standalone visual room with a preview camera, skybox,
three lights and a hidden floor collision box. The room walls/ceiling/layout
geoms are visual-only (`contype=0`); the floor collision box is in group 3
(hidden by default). A separate G2 pick-and-place variant that overlays this room
is provided at `model/scene_pick_factory.xml` (built by
`build/build_factory_scene.py`).  In that variant the G2 is moved to the room's
**handoff table**, the original standalone table is disabled, the handoff
tabletop gets a hidden collision box, the room's open `uncertain_box` gets
collision bottom/walls/divider and becomes the drop tray, and six free cubes
(red + five colours) are placed within the right-arm workspace.  The variant
uses the HD concrete and ceiling maps above; the room itself remains
visual-only.  See the project README.

## Reproduce

The asset conversion is in [`tools/extract_factory_room.py`](../../tools/extract_factory_room.py).
It needs `usd-core` (not part of the main runtime requirements) and an
unpacked copy of the source USDZ:

```bash
unzip 08_factory_v06.usdz -d /tmp/factory_usd
uv pip install usd-core
uv run --with usd-core --with numpy --with pillow python tools/extract_factory_room.py --usd-root /tmp/factory_usd --out assets/factory_room
```

The script regenerates the OBJ/texture/stat files. `room_scene.xml` is a
hand-maintained scene definition (materials, lights, camera, floor collider).

## Source, license and citation

The source file is:

- Dataset: [ES-Lab/ESEnv-2k](https://huggingface.co/datasets/ES-Lab/ESEnv-2k)
- Environment: Factory Floor (`08_factory`), variant `v06`
- File: `envs/08_factory/08_factory_v06.usdz` — 103,615,657 bytes
- SHA256: `6f23445000d225c0370e21850d62f6cfb05f9bf69f1a6615b374549b2972e250`
- Project page: <https://embodiedsmith.github.io/esenv-2k/>
- Project hub: <https://github.com/EmbodiedSmith/embodiedsmith-project>
- Paper: <https://arxiv.org/abs/2610.07969>

As of 2026-12-21, the ESEnv-2k project hub displays a badge
`License: To be announced`; the Hugging Face dataset card has no `license`
field and the project hub repository has no `LICENSE` file. The exact
redistribution terms are therefore not yet published. The repository owner has
chosen to make this project public with these derived files retained; this does
not grant or imply any license from ESEnv-2k. **Confirm the final license or
obtain permission from the authors before reusing or redistributing these
files.** The official G2 model and Genie Sim calibration licenses do not cover
this factory asset.

If you use this environment in research, please cite:

```bibtex
@article{qin2026embodiedsmith,
  title = {EmbodiedSmith: Scaling Embodied Data through Recursive
           Self-Improvement Flywheel in Simulation},
  author = {Qin, Yikai and Deng, Yifei and Liang, Mingjian and
            Song, Wenxuan and Lin, Zepeng and Jiang, Zhiyi and
            Fu, Jiajun and Sun, Qiao and Lei, Huashuo and
            Gong, Xicheng and Chen, Jiayi and Zhao, Han and
            Bai, Shuanghao and Ding, Pengxiang and
            Wang, Pengwei and Li, Haoang},
  journal = {arXiv preprint arXiv:2610.07969},
  year = {2026}
}
```
