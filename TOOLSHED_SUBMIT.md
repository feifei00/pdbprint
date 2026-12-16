# UCSF ChimeraX Toolshed 提交指南 (`ChimeraX-PDBPrint`)

登录地址：https://cxtoolshed.rbvi.ucsf.edu/ （使用 Google 账号 Sign In -> 点击 **Submit a Bundle**）

---

## 1. 待上传 Wheel 文件路径
`E:\分子模型打印系统开发\chimerax-protein3mf\dist\chimerax_pdbprint-0.4.1-py3-none-any.whl`

---

## 2. 网页表单可直接复制粘贴内容

### Bundle Name / Display Title
`PDBPrint`（Package Name: `ChimeraX-PDBPrint`）

### Maintainer / Email
`Yunjie Shi <shiyunjie@gmail.com>`

### Categories
`General`（如页面支持多选，可补充 `Structure Analysis` / `3D Printing` 标签）

### License
`MIT`

### Homepage / Documentation URL
`https://pdbprint.com`

### Short Summary（一句话简介）
`Sequence-clustered multi-color coloring, printable cartoon/molecule geometry, magnet holes, and single-mesh paint_color 3MF export for Bambu Studio, OrcaSlicer, and PrusaSlicer.`

### Full Description（英文详细说明，可直接贴入 Toolshed 描述框）
```markdown
**PDBPrint** turns UCSF ChimeraX into a complete multi-color 3D printing studio for proteins, macromolecular assemblies, and small molecules.

### Highlights
- **Smart Filament Coloring**: Homologous sequence clustering + spatial adjacency graph coloring so touching subunits never share colors while identical chains reuse filament slots (supports 2–15 AMS/MMU colors, secondary structure, and AlphaFold pLDDT confidence coloring).
- **Clean Single-Mesh Native 3MF Export**: Writes closed manifold meshes with per-triangle `paint_color` (Bambu Studio / OrcaSlicer) and `slic3rpe:mmu_segmentation` (PrusaSlicer) encoding—avoiding open boundary seams created by per-color sub-object splitting.
- **Printable Cartoon & Small Molecules**: Thickened ribbons with backbone H-bond struts, disulfide bridges, MST auto-struts for floating domains/ligands, safe AlphaFold low-pLDDT tail trimming, and small-molecule ball-and-stick meshes with double/triple bonds and Kekulé / delocalized π-ring aromatics.
- **Magnets, DFM & Orientation**: Automatic blind magnet cavities / pocket clipping (`negative_part` fallback built-in; optional `manifold3d` CSG Boolean), interior negative-volume cavity removal, 0.45 mm proximity body checking, and 26-direction print orientation optimization.

### Usage
- Menu: **Tools -> General -> PDBPrint**
- Command: `pdbprint` (or alias `h3c_color`)

### Privacy & Offline Guarantee
All mesh processing, coloring, DFM checks, and 3MF generation execute **100% locally on the user's machine**. No molecular coordinates or telemetry are uploaded. The optional `pdbprint.com` button only opens an external browser tab when clicked by the user.
```

---

## 3. 提交时建议准备的 3 张高清截图（PNG / JPG）
1. **主界面 + 多链蛋白质着色效果图**（打开一个多聚体蛋白如 `6FS8` 或 `1A3N`，右侧打开 PDBPrint 面板，左侧 ChimeraX 3D 视口展示多色融合表面）。
2. **Bambu Studio / OrcaSlicer 导入效果对比图**（同一 `paint_color` `.3mf` 拖入 Bambu Studio 后按颜色槽清晰渲染且无需修复流形）。
3. **Cartoon 加强棒 / 磁吸剖切效果图**（展示加厚飘带+氢键支撑棒，或半剖+粉色磁铁盲孔预览效果）。

---

## 4. 给 UCSF 审核员的补充备注（可选 Reviewer Notes）
`All mesh processing and 3MF export happen 100% locally offline without sending coordinates or telemetry anywhere. Tested cleanly on UCSF ChimeraX 1.11 Windows (nogui + GUI).`
