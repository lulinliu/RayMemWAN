from __future__ import annotations

import runpy
import sys
from pathlib import Path

from ray_wan.models.wan22_backbone import patch_wan22_flash_attention_fallback


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    wan_root = repo_root / "Wan2.2"
    if str(wan_root) not in sys.path:
        sys.path.insert(0, str(wan_root))

    import wan  # noqa: F401

    patched = patch_wan22_flash_attention_fallback()
    if patched:
        print("Ray_WAN: patched Wan2.2 flash_attention with SDPA fallback", flush=True)

    generate_py = wan_root / "generate.py"
    sys.argv = [str(generate_py), *sys.argv[1:]]
    runpy.run_path(str(generate_py), run_name="__main__")


if __name__ == "__main__":
    main()
