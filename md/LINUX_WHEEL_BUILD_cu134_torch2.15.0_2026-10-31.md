# FlashAttention 2.9.2.post2 Linux Wheel Build Guide (cu134 / torch 2.15.0 / cp314)

Complete build procedure for the Linux wheels produced on 2026-10-31:

- flash_attn-2.9.2.post2+cu134torch2.15.0cxx11abitrue.blackwell-cp314-cp314-linux_x86_64.whl (347.6 MB, sm_100/120/121)
- flash_attn-2.9.2.post2+cu134torch2.15.0cxx11abitrue.legacy-cp314-cp314-linux_x86_64.whl (313.2 MB, sm_80/89/90)

Build host: Windows + WSL2 Ubuntu 26.04 (distro Ubuntu, vhdx on D:\WSL\Ubuntu).
Tested on RTX 5060 Ti (sm_120) with torch 2.15.0+cu134 / CUDA 13.4.

---

## 1. Wheels are split - do not combine archs

A single .so containing SASS for all 6 archs (sm_80/89/90/100/120/121) exceeds the
ELF x86-64 PC32 relocation range (~2 GB text). The link fails with
"relocation truncated to fit: R_X86_64_PC32" / "PC-relative offset overflow in PLT entry".
This applies on Linux and Windows alike (Windows PE also failed, which is why the
canonical Windows builds are already split into .blackwell / .legacy).

| wheel | FLASH_ATTN_CUDA_ARCHS |
|---|---|
| blackwell | 100;120;121 |
| legacy | 80;89;90 |

---

## 2. Build environment (WSL2 Ubuntu 26.04)

### 2.1 Base packages

    apt-get update
    apt-get install -y build-essential ninja-build pkg-config python3.14-dev

Note: python3.14-dev is mandatory; without it the build fails with
"#include <Python.h>" -> "compilation terminated".

### 2.2 CUDA Toolkit 13.4

    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
    dpkg -i /tmp/cuda-keyring.deb
    apt-get update
    apt-get install -y cuda-toolkit-13-4 cuda-nvcc-13-4 cuda-cudart-dev-13-4 \
      cuda-cccl-13-4 cuda-crt-13-4 cuda-culibos-dev-13-4 cuda-driver-dev-13-4 \
      libnvvm-13-4 libnvptxcompiler-13-4 libcublas-dev-13-4 libcusolver-dev-13-4 \
      libcufft-dev-13-4 libcurand-dev-13-4 libnvjpeg-dev-13-4 libcusparse-dev-13-4 cuda-nvtx-13-4
    nvcc --version   # expected: release 13.4, V13.4.92

### 2.3 Python 3.14 venv + torch 2.15.0+cu134

    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=/root/.local/bin:$PATH
    uv venv /root/fa314 --python /usr/bin/python3.14
    export UV_HTTP_TIMEOUT=300
    uv pip install --python /root/fa314/bin/python pip setuptools wheel psutil ninja packaging
    uv pip install --python /root/fa314/bin/python torch==2.15.0+cu134 --index-url https://download.pytorch.org/whl/cu134
    /root/fa314/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)"
    # expected: 2.15.0+cu134 13.4 True

cxx11abi must be True; the wheel tag derives from it automatically.

---

## 3. Memory configuration (critical for MAX_JOBS=6)

Each blackwell kernel compile spawns nvcc + cicc (CuTe template instantiation)
peaking at ~4-10 GB; six parallel jobs transiently demand ~60 GB.

.wslconfig (C:\Users\<user>\.wslconfig):

    [wsl2]
    memory=58GB
    swap=32GB
    swapFile=C:\\WSL\\swap.vhdx

Inside the distro (storage physically on D:), add a second 32 GB swap file:

    fallocate -l 32G /root/.swapfile_d32
    chmod 600 /root/.swapfile_d32
    mkswap /root/.swapfile_d32
    swapon /root/.swapfile_d32
    echo '/root/.swapfile_d32 none swap sw 0 0' >> /etc/fstab

Facts learned here (do not repeat the failures):

- WSL2 guests cannot use the Windows pagefile directly. Guest peak demand above
  guest RAM causes a guest OOM kill unless guest-side swap exists.
- Swap total 32+32 = 64 GB absorbed the 6-job transient peak (~60 GB) with zero OOM.
- A single 96 GB swap file was explicitly forbidden on D: (use the split C:/D: layout).
- Do NOT set systemd MemoryHigh below the commanded budget (e.g. 40G/52G caps on a
  58 GB order throttle the compilers and stall the build).

### 3.1 Running the build unattended (survives client disconnect)

WSL stops the VM shortly after the last wsl.exe client exits, killing builds.
Two-part fix used here:

1. Keep-alive client via Windows Task Scheduler:
   schtasks /Create /TN "WSL-KeepAlive-fa" /TR "wsl.exe -d Ubuntu -u root -- sleep 108000" /SC ONCE /ST 00:00 /F
   then: schtasks /Run /TN "WSL-KeepAlive-fa"
2. Run the build as a systemd transient unit inside the distro (survives exec-client exit):
   systemd-run --unit=fa-both22 --collect bash <fa-both.sh>

Never launch long WSL jobs through ad-hoc Start-Process pwsh chains - the job
object kill propagates SIGINT into ninja ("ninja: build stopped: interrupted by user").

---

## 4. Source preparation

Source lives at D:\USERFILES\GitHub\flash-attention (fork origin
https://github.com/ussoewwin/flash-attention). Copy into WSL read-only:

    tar -C /mnt/d/USERFILES/GitHub/flash-attention -cf - --exclude=./dist --exclude=./build . | tar -C /root/flash-attention-blackwell -xf -
    git config --global --add safe.directory /root/flash-attention-blackwell

- csrc/cutlass submodule must be present (v4.6.2 on the Windows checkout is copied
  along) - setup.py runs `git submodule update --init csrc/cutlass`.
- Version/feature patch (already in the fork): setup2.py is the canonical entry
  (WindowsWhlBuilder_cuda_2/3.bat use it). Its get_package_version() hardcodes
  2.9.2.post2 and appends FLASH_ATTN_LOCAL_VERSION as the local version.
  The generic setup.py fails on this fork (AttributeError: NoneType group)
  - always use setup2.py.

---

## 5. Build

### 5.1 fa-split.sh (blackwell example)

    #!/bin/bash
    exec > /root/fa-split-$(date +%H%M%S).log 2>&1
    TAG=blackwell
    ARCHS="100;120;121"
    DST=/root/flash-attention-$TAG
    cd $DST
    export PATH=/usr/local/cuda-13.4/bin:/root/.local/bin:$PATH
    export CUDA_HOME=/usr/local/cuda-13.4
    export MAX_JOBS=6
    export FLASH_ATTENTION_FORCE_BUILD=TRUE
    export FLASH_ATTN_LOCAL_VERSION=cu134torch2.15.0cxx11abiTRUE.$TAG
    export FLASH_ATTN_CUDA_ARCHS=$ARCHS
    export BUILD_TARGET=cuda
    export DISTUTILS_USE_SDK=1
    /root/fa314/bin/python setup2.py bdist_wheel --dist-dir dist

For legacy: TAG=legacy, ARCHS="80;89;90".

Environment meaning:

| var | effect |
|---|---|
| FLASH_ATTENTION_FORCE_BUILD=TRUE | compile from source, never fetch a prebuilt wheel |
| FLASH_ATTN_CUDA_ARCHS | gencode set (see split table) |
| FLASH_ATTN_LOCAL_VERSION | becomes 2.9.2.post2+<value> (no rename step needed) |
| MAX_JOBS=6 | ninja parallelism (Owner-spec; 6 is the standing value) |
| BUILD_TARGET=cuda | force CUDA extension (skip ROCM auto path) |

Incremental notice: never `rm -rf build` between restarts - ninja reuses finished
.o files, and a full blackwell pass is ~96 kernels.

### 5.2 fa-both.sh chain and unattended run

fa-both.sh runs blackwell then legacy sequentially (sequentially to avoid
memory overlap; with 64 GB swap both could also run concurrently).

    systemd-run --unit=fa-both22 --collect bash /mnt/c/.../fa-both.sh

Monitor: systemctl is-active fa-both22, log at /root/fa-split-*.log.

---

## 6. Chain-end failure modes (from the 2026-10-31 incident)

- "ninja: build stopped: interrupted by user" = something SIGINTed ninja -
  usually the runner process tree dying (exec call cleanup) or the WSL VM shutting
  down after its last client left. It is NOT a compile error.
- OOM-kill on cicc = guest memory exhausted; fix with swap, never by reducing
  the commanded MAX_JOBS.
- If the VM dies (dxg errors in journal are a marker), wsl --shutdown, re-run the
  keep-alive task, and re-launch the chain - ninja resumes from finished .o.

---

## 7. Result (2026-10-31)

| wheel | size | SHA256 |
|---|---|---|
| blackwell | 347.6 MB | 902699F76CD599997C97656D38D8A9CB5068D7E0BB672B8DF0ABBE6474753C74 |
| legacy | 313.2 MB | 072931FB3A2BFB116165C19D7550CBD2B48D08AFEA1F26E23F232C4F18EB8B71 |

Note: the local-version tag in the produced file names is lowercase "cxx11abitrue"
(set by FLASH_ATTN_LOCAL_VERSION). Functionally identical to "TRUE".

### 7.1 Runtime verification (performed)

    uv pip install --python /root/fa314/bin/python <blackwell.whl>
    /root/fa314/bin/python - <<EOF
    import torch, flash_attn
    print(torch.__version__, torch.version.cuda, flash_attn.__version__)
    from flash_attn import flash_attn_func
    q = torch.randn(2,128,8,64,dtype=torch.bfloat16,device=cuda)
    k = torch.randn(2,128,8,64,dtype=torch.bfloat16,device=cuda)
    v = torch.randn(2,128,8,64,dtype=torch.bfloat16,device=cuda)
    out = flash_attn_func(q,k,v,causal=True)
    torch.cuda.synchronize()
    print(tuple(out.shape), out.dtype, out.device)
    EOF
    # observed: 2.15.0+cu134 13.4 / 2.9.2.post2 / RTX 5060 Ti / (2,128,8,64) bfloat16 cuda:0

Both wheels are shipped in flash-attention/dist/.