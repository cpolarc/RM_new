# 在 RTX 6000D 上安装和验证 Blender Cycles

用于 [sim/bench.py](../sim/bench.py) 的无界面仿真。已在 Linux x86_64、glibc 2.35、NVIDIA 驱动 595.71.05 上验证 CPython 3.13.18 和 Blender 5.2.6 LTS。Cycles 同时识别 CUDA 与 OptiX，单卡 OptiX 完成了 32×32、1 次采样的空场景测试。

**版本要匹配。** 本次使用的官方包是 `bpy-5.2.6-cp313-cp313-manylinux_2_28_x86_64.whl`。其中 `cp313` 对应 CPython 3.13，`manylinux_2_28_x86_64` 要求 x86_64 和 glibc 2.28 及以上。直接在 Python 3.12 中安装会报 `No matching distribution found`。下面用 3.12 准备安装工具，用独立的 3.13 环境运行 Blender。检测和回放环境可继续按 [BUILD.md](BUILD.md) 配置。

## 1. 准备工作目录

从仓库根目录打开独立的 Bash 会话。首次安装需要联网，准备带 `venv` 的 Python 3.12、`nvidia-smi`、`ldd` 和 `sha256sum`。先确认显卡及当前任务，选择分配给自己的空闲设备。已有本指南创建的环境时，直接跳到第 4 节。

```bash
set -euo pipefail
ROOT="$PWD"
D="$ROOT/.rm27-build/sim_env"
PY_BOOT="$(command -v python3.12)"
uname -m
getconf GNU_LIBC_VERSION
nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
ldconfig -p | grep -F 'libcuda.so.1'
ldconfig -p | grep -F 'libnvoptix.so.1'
mkdir -p "$(dirname "$D")"
mkdir "$D"
cd "$D"
mkdir -p home tmp cache/{cuda,optix,pip,uv} config share wheelhouse
cat > paths.sh <<'SH'
export RM_SIM_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export HOME="$RM_SIM_ENV/home" TMPDIR="$RM_SIM_ENV/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$RM_SIM_ENV/cache" XDG_CONFIG_HOME="$RM_SIM_ENV/config"
export XDG_DATA_HOME="$RM_SIM_ENV/share" PIP_CACHE_DIR="$RM_SIM_ENV/cache/pip"
export CUDA_CACHE_PATH="$RM_SIM_ENV/cache/cuda" OPTIX_CACHE_PATH="$RM_SIM_ENV/cache/optix"
export UV_CACHE_DIR="$RM_SIM_ENV/cache/uv" UV_PYTHON_INSTALL_DIR="$RM_SIM_ENV/py"
export UV_PYTHON_BIN_DIR="$RM_SIM_ENV/bin" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
SH
source ./paths.sh
"$PY_BOOT" -m venv .venv
.venv/bin/python -m pip install --index-url https://pypi.org/simple uv==0.14.0
.venv/bin/uv python install 3.13.18 --no-bin
.venv/bin/uv venv --python 3.13.18 --managed-python bpy_venv
```

## 2. 校验官方 wheel 并离线安装

继续在 `$D` 执行。主包约 403 MB，下载后按 PyPI 发布记录核对 SHA-256。保留 `wheelhouse`、版本清单和校验文件，后续可在兼容的 Python 3.13 环境重复安装。

```bash
cat > versions.txt <<'REQ'
bpy==5.2.6
attrs==26.1.0
cattrs==26.2.1
certifi==2026.11.20
charset-normalizer==3.5.3
cython==3.3.2
idna==3.22
numpy==2.6.0
requests==2.34.2
typing-extensions==4.16.0
urllib3==2.8.1
zstandard==0.26.0
REQ
.venv/bin/python -m pip download --index-url https://pypi.org/simple \
  --python-version 3.13 --only-binary=:all: --dest wheelhouse -r versions.txt
.venv/bin/python - <<'PY' > bpy.sha256
import json, urllib.request
with urllib.request.urlopen("https://pypi.org/pypi/bpy/5.2.6/json", timeout=30) as response:
    releases = json.load(response)["urls"]
name = "bpy-5.2.6-cp313-cp313-manylinux_2_28_x86_64.whl"
item, = [r for r in releases if r["filename"] == name]
print(item["digests"]["sha256"], " wheelhouse/" + name)
PY
sha256sum -c bpy.sha256
sha256sum wheelhouse/*.whl > SHA256SUMS
.venv/bin/uv pip install --python "$D/bpy_venv/bin/python" \
  --no-index --find-links wheelhouse -r versions.txt
.venv/bin/uv pip check --python "$D/bpy_venv/bin/python"
cat > activate_bpy.sh <<'SH'
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
export LD_LIBRARY_PATH="$RM_SIM_ENV/syslib/extracted/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$RM_SIM_ENV/bpy_venv/bin/activate"
SH
source ./activate_bpy.sh
ldd "$VIRTUAL_ENV"/lib/python3.13/site-packages/bpy/*.so | grep 'not found' || true
```

## 3. 按需补齐系统库

如果 `ldd` 没有列出缺失库，跳到第 4 节。实测 Ubuntu 22.04 精简镜像缺少 `libSM.so.6` 和 `libICE.so.6`。以下命令仅适用于 Ubuntu Jammy amd64，使用 `gpgv` 和已有的 Ubuntu 可信密钥环校验发行签名，再校验索引和软件包摘要。用 `dpkg-deb` 提取到本目录，无需修改系统或刷新全局软件源。其他发行版请使用对应版本的包。

```bash
mkdir -p "$D/syslib/pkgs"
cd "$D/syslib/pkgs"
python - <<'PY'
from pathlib import Path
import hashlib, lzma, subprocess, urllib.request

base = "https://archive.ubuntu.com/ubuntu/"
def fetch(path, name, sha=None):
    with urllib.request.urlopen(base + path, timeout=60) as response:
        data = response.read()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit("SHA-256 mismatch " + name)
    Path(name).write_bytes(data)
    return data

release = fetch("dists/jammy/InRelease", "InRelease")
subprocess.run(["gpgv", "--keyring", "/usr/share/keyrings/ubuntu-archive-keyring.gpg",
                "InRelease"], check=True)
index = "main/binary-amd64/Packages.xz"
digest, = [s.split()[0] for s in release.decode().splitlines()
           if s.endswith(" " + index) and len(s.split()[0]) == 64]
raw = fetch("dists/jammy/" + index, "Packages.xz", digest)
packages = lzma.decompress(raw).decode()
for name in ("libsm6", "libice6"):
    block = packages.split("Package: " + name + "\n", 1)[1].split("\n\n", 1)[0]
    fields = dict(s.split(": ", 1) for s in block.splitlines()
                  if ": " in s and not s.startswith(" "))
    fetch(fields["Filename"], name + ".deb", fields["SHA256"])
    subprocess.run(["dpkg-deb", "--extract", name + ".deb", "../extracted"], check=True)
PY
cd "$D"
sha256sum syslib/pkgs/*.deb syslib/pkgs/{InRelease,Packages.xz} >> SHA256SUMS
ldd "$VIRTUAL_ENV"/lib/python3.13/site-packages/bpy/*.so | grep -E 'libSM|libICE|not found'
```

两项都应解析到 `syslib/extracted/usr/lib/x86_64-linux-gnu`。若缺的是 `libcuda.so.1` 或 `libnvoptix.so.1`，先检查宿主驱动和容器的 GPU 库挂载。仅安装 Python 包无法提供驱动。

## 4. 验证无界面导入和 OptiX

在**仓库根目录的新 Bash 会话**运行。`activate_bpy.sh` 会将 HOME、临时文件和缓存指向安装目录，用完后退出该会话。示例选择第 0 张卡，已有调度器分配设备时保留它的设置。

```bash
set -euo pipefail
source .rm27-build/sim_env/activate_bpy.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
(cd "$RM_SIM_ENV" && sha256sum -c SHA256SUMS)
python -c 'import bpy, sys; print(sys.executable, bpy.app.version_string, bpy.app.background)'
python -m sim.bench --help
```

应显示 `bpy_venv/bin/python`、`5.2.6 LTS` 和 `True`。下面的检查脚本只需保存一次。默认只枚举设备，带 `--render-test` 时才会执行一次空场景渲染，结果保留在内存。

```bash
cat > "$RM_SIM_ENV/check_devices.py" <<'PY'
import sys
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.refresh_devices()
for kind in ("CUDA", "OPTIX"):
    prefs.compute_device_type = kind
    devices = [d for d in prefs.devices if d.type == kind]
    print(kind, [d.name for d in devices])
    targets = [d for d in devices if "RTX 6000D" in d.name]
    if len(targets) != 1:
        raise SystemExit(f"Expected one visible RTX 6000D for {kind}")

if "--render-test" in sys.argv:
    for device in prefs.devices:
        device.use = device.id == targets[0].id
    if [d.type for d in prefs.devices if d.use] != ["OPTIX"]:
        raise SystemExit("OptiX selection failed")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 1
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(scene.camera)
    status = bpy.ops.render.render(write_still=False)
    print("OptiX 32x32", status)
    if status != {"FINISHED"}:
        raise SystemExit(1)
PY
python "$RM_SIM_ENV/check_devices.py"
```

确认 `CUDA`、`OPTIX` 两行均列出 `NVIDIA RTX 6000D`。设备空闲时再执行一次渲染验证。

```bash
nvidia-smi
python -u "$RM_SIM_ENV/check_devices.py" --render-test 2>&1 | tee "$RM_SIM_ENV/smoke.log"
```

成功时末行包含 `FINISHED`。实测环境出现过 AMD HIP 库缺失的 `HIPEW initialization failed` 提示，NVIDIA 的两项枚举和单卡 OptiX 测试仍通过。空场景只验证设备可用性，无法据此推算正式场景的帧率。

## 5. 可选的项目单帧检查

从仓库根目录、同一已激活环境执行。以下命令会实际渲染第 1 段的第 0 帧，输出目录每次新建，避免覆盖已有样本。

```bash
OUT="$(mktemp -d "$RM_SIM_ENV/tmp/bench.XXXXXX")"
python -m sim.bench --device OPTIX --sections 1 --frames 0 \
  --samples 1 --no-denoise --out "$OUT"
(cd "$OUT/01" && python - <<'PY'
import hashlib, json, pathlib
record = json.loads(pathlib.Path("0000.json").read_text())
print(record["render"])
assert record["render"]["device"] == "OPTIX"
assert any("6000D" in name for name in record["render"]["gpus"])
assert record["sha256"] == hashlib.sha256(pathlib.Path("0000.png").read_bytes()).hexdigest()
PY
)
```

`--sections` 从 1 开始，`--frames` 从 0 开始。1 次采样且关闭降噪仅用于调通。正式采集时根据实验设置指定采样次数和降噪选项，并保留每帧的 JSON 记录。
