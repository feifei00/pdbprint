from chimerax.core.toolshed import BundleAPI


class _PDBPrintAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def start_tool(session, bi, ti):
        from .tool import PDBPrintTool
        return PDBPrintTool(session, ti.name)

    @staticmethod
    def register_command(bi, ci, logger):
        from chimerax.core.commands import CmdDesc, register
        from chimerax.core.tools import get_singleton
        from .tool import PDBPrintTool

        def _open_studio(session):
            return get_singleton(session, PDBPrintTool, "PDBPrint", create=True)

        desc = CmdDesc(synopsis=ci.synopsis or "Open PDBPrint Multi-Color 3D Print Studio")
        register(ci.name, desc, _open_studio, logger=logger)


bundle_api = _PDBPrintAPI()
