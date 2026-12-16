"""Blender Add-on entry point for PDBPrint Multi-Color Protein & Molecule 3MF Studio."""

import bpy

from .operators import CLASSES as OP_CLASSES
from .operators import PDBPrintSceneProperties
from .panel import CLASSES as PANEL_CLASSES

bl_info = {
    "name": "PDBPrint Multi-Color 3MF Studio",
    "author": "Yunjie Shi (shiyunjie@gmail.com)",
    "version": (0, 6, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > PDBPrint | File > Export > PDBPrint 3MF (.3mf)",
    "description": "Export watertight single-mesh paint_color 3MF from MolecularNodes and Blender meshes",
    "doc_url": "https://pdbprint.com",
    "tracker_url": "https://github.com/feifei00/pdbprint/issues",
    "category": "Import-Export",
}


def _menu_func_export(self, context):
    self.layout.operator("pdbprint.export_3mf", text="PDBPrint Multi-Color 3MF (.3mf)")


def register():
    for cls in OP_CLASSES:
        bpy.utils.register_class(cls)
    for cls in PANEL_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.pdbprint = bpy.props.PointerProperty(type=PDBPrintSceneProperties)
    bpy.types.TOPBAR_MT_file_export.append(_menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(_menu_func_export)
    if hasattr(bpy.types.Scene, "pdbprint"):
        del bpy.types.Scene.pdbprint
    for cls in reversed(PANEL_CLASSES):
        bpy.utils.unregister_class(cls)
    for cls in reversed(OP_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
