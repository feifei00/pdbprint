# PDBPrint — ChimeraX, PyMOL & Blender Multi-Color 3D Printing Suite

Multi-color protein and molecular 3D printing studio for **UCSF ChimeraX**, **PyMOL**, and **Blender (MolecularNodes)** — designed for multi-material printers such as Bambu Lab, OrcaSlicer, and PrusaSlicer MMU, sharing a single pure-Python/NumPy geometry & native `paint_color` 3MF core (`src/core/`).

- **Website**: https://pdbprint.com
- **Author / Contact**: Yunjie Shi (`shiyunjie@gmail.com`)
- **License**: MIT ([LICENSE](LICENSE))

---

## Key Features

- **Sequence-Clustered & Spatial-Adjacency Coloring**:
  - Automatically groups homologous polymer chains and assigns filament colors so spatially adjacent subunits never clash while identical chains reuse filament slots (Matte PLA, Okabe-Ito, David Goodsell, Morandi, High-Contrast, and custom JSON palettes).
  - Supports secondary-structure coloring and AlphaFold pLDDT 4-band confidence coloring plus per-group / per-chain manual overrides.
- **Single-Mesh Multi-Color Native 3MF Engine**:
  - Exports closed watertight meshes with per-triangle `paint_color` (Bambu Studio / OrcaSlicer) and `slic3rpe:mmu_segmentation` (PrusaSlicer MMU) attributes—**no open sub-object splitting** and **zero dependency** on external 3MF plugins.
  - Built-in CIELAB color quantization and palette snapping (auto-clamps to ≤15 AMS filament slots).
- **Printable Molecular & Cartoon Geometry**:
  - **Fused Surface**: Solvent-excluded enclosed molecular surface + `color zone` color projection.
  - **Cartoon + Struts**: Thickened ribbons with real backbone H-bond struts, solid CYS disulfide bridges, MST auto-struts for floating ligands/chains, and safe AlphaFold low-pLDDT disordered-tail trimming (auto-protects X-ray crystal B-factors).
  - **Small Molecule**: Ball-and-stick / Stick / VDW with independent hydrogen scaling, double/triple bonds, and switchable Kekulé vs. delocalized π-ring aromatics + CPK coloring.
- **Assembly & DFM Tools**:
  - Interface blind magnet holes and plane half-split clipping (`manifold3d` CSG Boolean when available, with automatic zero-dependency Bambu `negative_part` fallback).
  - Automatic removal of enclosed negative-volume interior cavities to prevent trapped internal supports.
  - 0.45 mm spatial-proximity printability & filament-cost DFM report (`printed_bodies`, manifoldness, bed fit).
  - 26-direction automatic print orientation optimization (`min_toolchanges` or `min_support`).

## Quick Start (UCSF ChimeraX)

1. Open any atomic structure in ChimeraX (e.g., `open 6fs8`).
2. Launch the tool via **`Tools → General → PDBPrint`**, or run command **`pdbprint`**.
3. Select a filament palette and run Steps 1–4 sequentially—or click **One-Click Workflow (Color → Fuse → Export)**.

## Quick Start (PyMOL)

1. Download **`PyMOL-PDBPrint-v0.6.3.zip`** (from [dist/](dist) or GitHub Releases).
2. In PyMOL, open **`Plugin → Plugin Manager → Install New Plugin → Choose file...`** and select `PyMOL-PDBPrint-v0.6.3.zip` (zero external `pip` dependencies; pure NumPy, works even without SciPy).
3. Launch the studio via **`Plugin → PDBPrint Studio (3D Print 3MF)...`**, or run PyMOL commands:
   - **`pdbprint`** — opens the studio window (bilingual 中文 / EN, background worker + progress bar).
   - **`pdbprint_export out.3mf, selection=all, mode=fused, size_mm=120, grid=0.65`** — one-line headless multi-color `.3mf` export (supports `mode=fused` pure-NumPy watertight Surface Nets or `mode=wrl` to capture Cartoon/Sticks/Spheres).

## Quick Start (Blender 3.6–4.5+ & MolecularNodes)

1. Download **`pdbprint_blender-0.6.3.zip`** (from [dist/](dist) or GitHub Releases).
2. In Blender:
   - **Blender 4.2+**: **`Edit → Preferences → Get Extensions → ▾ (top-right arrow) → Install from Disk...`** → select `pdbprint_blender-0.6.3.zip`.
   - **Blender 3.6–4.1**: **`Edit → Preferences → Add-ons → Install...`** → select `pdbprint_blender-0.6.3.zip` and enable **PDBPrint Multi-Color 3MF Studio**.
3. Open **3D Viewport Sidebar (`N`) → `PDBPrint`** tab (or **`File → Export → PDBPrint Multi-Color 3MF (.3mf)`**) — automatically extracts evaluated **MolecularNodes** Geometry Nodes instances, `Color` attributes, Principled BSDF materials, removes cavities, and exports native single-mesh `paint_color` `.3mf`.

## Optional Dependency (`manifold3d`)

`ChimeraX-PDBPrint` works out of the box with zero external binary dependencies.  
If you use interface magnet holes and want direct CSG Boolean subtraction inside the exported mesh instead of Bambu Studio `negative_part` cavities, you may optionally install `manifold3d` inside ChimeraX's Python (`chimeraX -m pip install manifold3d`).

## Privacy & Local Processing

All geometry extraction, mesh cleaning, color quantization, orientation optimization, and `.3mf` archive creation run **100% locally and offline** on your computer. `ChimeraX-PDBPrint` never collects telemetry and never uploads atomic coordinates or user files automatically. The **"Upload & Instant Quote at pdbprint.com"** button simply opens `https://pdbprint.com` in your system web browser when explicitly clicked.

## Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25538889.svg)](https://doi.org/10.5281/zenodo.25538889)

If you use **PDBPrint** in your research, publications, or educational models, please cite it via the **Cite this repository** button on GitHub (`CITATION.cff`) or:

```bibtex
@software{shi_pdbprint_2026,
  author  = {Shi, Yunjie},
  title   = {{PDBPrint: Multi-Color Protein \& Molecular 3D Printing Studio}},
  version = {0.6.8},
  year    = {2026},
  doi     = {10.5281/zenodo.25538889},
  url     = {https://doi.org/10.5281/zenodo.25538889}
}
```

