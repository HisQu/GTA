import importlib.metadata
import json
import subprocess
import sys
import unittest


class TestStdlibShadowingGuard(unittest.TestCase):
    def test_subprocess_uuid_resolves_to_stdlib(self) -> None:
        code = """
import json
import sysconfig
import uuid

print(json.dumps({
    "uuid_file": getattr(uuid, "__file__", ""),
    "stdlib": sysconfig.get_paths().get("stdlib", ""),
}))
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        uuid_file = payload["uuid_file"].replace("\\", "/").lower()
        stdlib = payload["stdlib"].replace("\\", "/").lower().rstrip("/")

        self.assertNotIn("site-packages/uuid.py", uuid_file)
        self.assertTrue(
            uuid_file.startswith(stdlib + "/"),
            f"uuid imported from non-stdlib path: {uuid_file}",
        )

    def test_no_known_stdlib_shadow_backports_installed(self) -> None:
        # Guard against legacy/backport packages that can shadow stdlib modules.
        banned = {
            "uuid",
            "pathlib",
            "typing",
            "enum34",
            "dataclasses",
            "asyncio",
            "functools32",
            "configparser",
        }
        installed = {
            (dist.metadata.get("Name") or "").strip().lower().replace("_", "-")
            for dist in importlib.metadata.distributions()
        }
        collisions = sorted(name for name in installed if name in banned)
        self.assertEqual(collisions, [], f"Banned shadowing packages installed: {collisions}")


if __name__ == "__main__":
    unittest.main()
