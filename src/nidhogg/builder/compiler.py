import shutil
import subprocess
import tempfile
from pathlib import Path

from ..transpiler.errors import TranspileErrorCollection


class OdinCompiler:
    def __init__(self, odin_path: str = "odin", runtime_dir: Path | None = None):
        self.odin_path = odin_path
        self.runtime_dir = runtime_dir or Path(__file__).parent.parent.parent / "runtime"

    def compile_to_shared_lib(
        self,
        odin_source: str,
        output_path: Path,
        pkg_name: str,
        errors: TranspileErrorCollection,
    ) -> Path | None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            pkg_dir = tmpdir / pkg_name
            pkg_dir.mkdir()
            (pkg_dir / f"{pkg_name}.odin").write_text(odin_source)

            runtime_dst = tmpdir / "nidhogg_runtime"
            self._copy_runtime(runtime_dst)

            cmd = [
                self.odin_path,
                "build",
                str(pkg_dir),
                "-build-mode:shared",
                "-out",
                str(output_path),
                f"-collection:nidhogg_runtime={runtime_dst}",
            ]

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if result.returncode != 0:
                    errors.add(
                        f"Odin compilation failed:\n{result.stderr}",
                        ctx="odin build",
                    )
                    return None
                return output_path
            except FileNotFoundError:
                errors.add(
                    f"Odin compiler not found at '{self.odin_path}'. "
                    "Install Odin from https://odin-lang.org",
                    ctx="odin build",
                )
                return None
            except subprocess.TimeoutExpired:
                errors.add("Odin compilation timed out after 60s", ctx="odin build")
                return None

    def _copy_runtime(self, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        for odin_file in self.runtime_dir.glob("*.odin"):
            shutil.copy2(odin_file, dst / odin_file.name)
