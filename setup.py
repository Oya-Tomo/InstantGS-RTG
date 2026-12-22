import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup

here = Path(__file__).resolve().parent
prefix = Path(sys.prefix)
binary = prefix / "bin"
if (binary / "x86_64-conda-linux-gnu-gcc").is_file() and (binary / "nvcc").is_file():
    os.environ["CUDA_HOME"] = str(prefix)
    os.environ["CUDA_INC_PATH"] = str(prefix / "targets" / "x86_64-linux" / "include")
    os.environ["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
    os.environ["CC"] = str(binary / "x86_64-conda-linux-gnu-gcc")
    os.environ["CXX"] = str(binary / "x86_64-conda-linux-gnu-g++")
    os.environ["CUDAHOSTCXX"] = os.environ["CXX"]

import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Compile one file per CPU, at most one per GiB of free memory (the largest needs 0.93 GiB). MAX_JOBS overrides it.
free_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
os.environ.setdefault("MAX_JOBS", str(max(1, min(len(os.sched_getaffinity(0)), free_kib // 1024**2))))

if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
    capabilities = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    if not capabilities:
        sys.exit("visible CUDA GPUs must be at least 1, got 0")
    if min(capabilities) < (8, 0):
        sys.exit("compute capability must be at least 8.0, got {}.{}".format(*min(capabilities)))


class BuildWithViewer(BuildExtension):
    """One Ninja run compiles the extension and the viewer, which links the same rasterizer objects."""

    def build_extensions(self):
        root = os.path.abspath(self.build_temp)
        link = self.compiler.link_shared_object
        self.compiler.link_shared_object = lambda objects, *args, **options: link(
            [path for path in objects if not path.startswith(f"{root}/viewer/")], *args, **options)
        super().build_extensions()

        destination = Path(self.build_lib, "instantgs/viewer")
        shared = (f"{viewer}/", "instantgs/rasterizer/", "instantgs/common/")
        objects = [f"{root}/{Path(path).with_suffix('.o')}" for path in sources if path.startswith(shared)]
        self.compiler.link_executable(objects, "instantgs-viewer", str(destination),
            libraries=["cudart", "glfw", "vulkan"], library_dirs=[str(prefix / "lib")],
            extra_postargs=["-Wl,-rpath,$ORIGIN/../../../..", "-pthread"], target_lang="c++")
        shutil.copytree(viewer / "third_party/inter", destination / "fonts", dirs_exist_ok=True)
        shutil.copy(viewer / "third_party/imgui/LICENSE.txt", destination / "ImGui-LICENSE.txt")
        (destination / "shaders").mkdir(exist_ok=True)
        for path in viewer.glob("shaders/*"):
            subprocess.run(["glslang", "-V", path, "-o", destination / f"shaders/{path.name}.spv"], check=True)


package, viewer = Path("instantgs"), Path("viewer")
context_source = package / "interface/context.cpp"
files = [*package.rglob("*"), *viewer.glob("*"), *viewer.glob("third_party/**/*")]
# Ninja starts jobs in this order: the CUDA files take longest.
sources = sorted((str(path) for path in files if path.suffix in {".cpp", ".cu"} and path != context_source),
                 key=lambda path: (path.endswith(".cpp"), path))
headers = sorted(str(path) for path in files if path.suffix in {".h", ".cuh"})
host_flags = ("-O3", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
              "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__", "-ffp-contract=off")
extension = CUDAExtension(name="_instantgs", sources=sources,
    include_dirs=[str(here / path) for path in (package, viewer, viewer / "third_party/imgui")],
    define_macros=[("GLFW_INCLUDE_NONE", None), ("IMGUI_IMPL_GLFW_DISABLE_X11", None)],
    depends=headers, extra_compile_args={"nvcc": ["-O3"], "cxx": list(host_flags)})
context = Extension("instantgs_cuda_context", sources=[str(context_source)], language="c++",
                    include_dirs=list(extension.include_dirs), libraries=["dl"], extra_compile_args=list(host_flags))
setup(name="instantgs", packages=["instantgs"],
      ext_modules=[extension, context], scripts=["viewer/instantgs-viewer"],
      cmdclass={"build_ext": BuildWithViewer})
