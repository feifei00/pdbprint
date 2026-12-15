"""ChimeraX BundleAPI entry point for Protein Multi-Color 3D Print Studio."""

from chimerax.core.toolshed import BundleAPI


class _Protein3MFAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def start_tool(session, bi, ti):
        from .tool import Protein3MFTool
        return Protein3MFTool(session, ti.name)

    @staticmethod
    def register_command(bi, ci, logger):
        from chimerax.core.commands import CmdDesc, register
        from chimerax.core.tools import get_singleton
        from .tool import Protein3MFTool

        def _open_studio(session):
            return get_singleton(session, Protein3MFTool, "Protein 3MF Studio", create=True)

        desc = CmdDesc(synopsis=ci.synopsis or "Open Protein Multi-Color 3D Print Studio")
        register(ci.name, desc, _open_studio, logger=logger)


bundle_api = _Protein3MFAPI()
