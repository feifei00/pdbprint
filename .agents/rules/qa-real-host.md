# Real-Host QA Verification Standard

1. **No Mock-Only Host Sign-Off**: Never rely solely on synthetic `DummyCmd` / `DummyAtom` mocks to validate PyMOL, ChimeraX, or Blender integrations. Mock objects hide real host API discrepancies (such as PyMOL `cmd.get_model()` returning `chempy.Atom` without `.color`).
2. **Mandatory Dedicated QA Pass Before Release**: Before declaring any plugin build ready or publishing to GitHub / Cloudflare / Toolshed, invoke a dedicated `qa-tester` subagent to execute `python scripts/qa_e2e_real.py` against the **final built archives** in `dist/` and **real installed host runtimes** (`C:\ProgramData\pymol\python.exe`, `ChimeraX-console.exe`, and PyQt6).
3. **Strict Separation of Duties**: The `qa-tester` agent must NOT modify production source files (`src/`, `pymol_plugin/`, `blender_addon/`, `pdbprint-web/`). Any `[FAIL]` blocks release until the defect is fixed, rebuilt, and re-verified by `qa-tester`.
4. **3MF Artifact Verification**: Every E2E test must inspect the actual exported `.3mf` archive to confirm `n_colors > 1` on multi-color scenes, presence of native `paint_color=` attributes, and watertight geometry (`boundary_edges == 0`).
