import shutil
import subprocess
import tempfile
from pathlib import Path

from ..transpiler.errors import TranspileErrorCollection


class OdinCompiler:
    def __init__(self, odin_path: str = "odin", runtime_dir: Path | None = None):
        self.odin_path = odin_path
        self.runtime_dir = runtime_dir or Path(__file__).parent.parent / "runtime"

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

            runtime_dst = tmpdir / "nidhogg_runtime"
            self._copy_runtime(runtime_dst)

            fixed_source = odin_source.replace(
                'import "nidhogg_runtime"',
                'import "../nidhogg_runtime"',
            )
            (pkg_dir / f"{pkg_name}.odin").write_text(fixed_source)

            cmd = [
                self.odin_path,
                "build",
                str(pkg_dir),
                "-build-mode:shared",
                f"-out:{output_path}",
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


class ZigCompiler:
    def __init__(self, zig_path: str = "zig"):
        self.zig_path = zig_path

    def compile_to_shared_lib(
        self,
        zig_source: str,
        output_path: Path,
        pkg_name: str,
        errors: TranspileErrorCollection,
    ) -> Path | None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            src_file = tmpdir / f"{pkg_name}.zig"
            src_file.write_text(zig_source)

            cmd = [
                self.zig_path,
                "build-lib",
                str(src_file),
                "-dynamic",
                "-OReleaseFast",
                f"-femit-bin={output_path}",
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
                        f"Zig compilation failed:\n{result.stderr}",
                        ctx="zig build-lib",
                    )
                    return None
                return output_path
            except FileNotFoundError:
                errors.add(
                    f"Zig compiler not found at '{self.zig_path}'. "
                    "Install Zig from https://ziglang.org",
                    ctx="zig build-lib",
                )
                return None
            except subprocess.TimeoutExpired:
                errors.add("Zig compilation timed out after 60s", ctx="zig build-lib")
                return None


class MojoCompiler:
    def __init__(self, mojo_path: str = "mojo"):
        self.mojo_path = mojo_path

    def compile_to_shared_lib(
        self,
        mojo_source: str,
        output_path: Path,
        pkg_name: str,
        errors: TranspileErrorCollection,
    ) -> Path | None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            src_file = tmpdir / f"{pkg_name}.mojo"
            src_file.write_text(mojo_source)

            cmd = [
                self.mojo_path,
                "build",
                str(src_file),
                "--emit", "shared-lib",
                "-o", str(output_path),
            ]

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if result.returncode != 0:
                    errors.add(
                        f"Mojo compilation failed:\n{result.stderr}",
                        ctx="mojo build",
                    )
                    return None
                return output_path
            except FileNotFoundError:
                errors.add(
                    f"Mojo compiler not found at '{self.mojo_path}'. "
                    "Install Mojo from https://www.modular.com",
                    ctx="mojo build",
                )
                return None
            except subprocess.TimeoutExpired:
                errors.add("Mojo compilation timed out after 120s", ctx="mojo build")
                return None
