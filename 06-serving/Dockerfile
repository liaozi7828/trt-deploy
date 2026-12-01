# p6 服务的 GPU 镜像。
#
# 构建：
#   docker build -t p6-serving:gpu \
#       --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ .
# 运行（模型从宿主机挂进去，镜像里不放权重）：
#   docker run --rm --gpus all -p 8000:8000 \
#       -v $HOME/.cache/huggingface:/home/app/.cache/huggingface:ro \
#       p6-serving:gpu
# 没有 GPU 时也能起（桩引擎，验证 HTTP/SSE/指标/优雅退出）：
#   docker run --rm -p 8000:8000 p6-serving:gpu --engine fake
#
# 为什么不用 nvidia/cuda 基础镜像：torch 的 Linux 轮子把 CUDA runtime / cuBLAS /
# cuDNN 全打在 wheel 里，镜像里再放一层 CUDA 是重复的。宿主只要有驱动
# （WSL2 里是 /usr/lib/wsl/lib/libcuda.so.1）+ nvidia-container-toolkit。
#
# 为什么用 uv 而不是 pip 装依赖：本机实测 `pip download`/`pip install` 在解析
# torch 这一大坨 nvidia-* 依赖时会**卡住十几分钟没有任何进展**（不是慢，是不动），
# 换成 uv 之后同样的源、同样的 wheel，几分钟装完。uv 只负责装：包一样进系统
# site-packages，`python -m pip list` 看得到，运行时没有 uv 参与。
#
# 为什么镜像里跑 `_selftest.py`：调度器/分配器/协议是纯 Python，构建期就能验；
# 有问题时镜像根本构建不出来，而不是等你 docker run 之后才发现。
#
# 版本必须和验证过的一致：torch 2.11.0(+cu128) / triton 3.6.0 / fastapi 0.165 /
# python 3.12。换版本请重跑 `_w23_check.py` 与三层自检。

FROM python:3.12-slim

# 默认官方源；国内构建传
#   --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
#   --build-arg TORCH_FIND_LINKS=https://mirrors.aliyun.com/pytorch-wheels/cu128/
# 用 ARG 不用 ENV：ENV 会把"某个地区镜像"永久写进镜像，换网络环境后还是它。
ARG PIP_INDEX_URL=https://pypi.org/simple
# torch 的 +cu128 轮子不在 PyPI 上，在 PyTorch 自己的索引里。
# find-links 指向"放着 whl 的目录"（官方是 .../whl/cu128/torch/，阿里云是整个 cu128 目录）。
ARG TORCH_FIND_LINKS=https://download.pytorch.org/whl/cu128/torch/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=120 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# gcc 是**运行时**依赖，不是构建依赖：Triton 第一次用到 GPU 时会用 C 编译器编一小段
# C 胶水（triton/backends/nvidia/driver.py 里的 CudaUtils），没有 gcc 就直接
# "RuntimeError: Failed to find C compiler"。slim 镜像里没有编译器，所以必须装。
# 实测：不装 gcc 时容器内 `cuda_available True` 但一跑 Triton kernel 就崩。
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --quiet --index-url "$PIP_INDEX_URL" uv

# 先装依赖再拷代码：改代码不会让依赖层失效。
COPY requirements-serving.txt /app/requirements-serving.txt
# --index-strategy unsafe-best-match：必须开。默认策略下 uv 只从第一个索引取包，
# 而 torch 的 +cu128 轮子只在 find-links 里有，nvidia-* 又只在 PyPI 镜像上有。
RUN uv pip install --system \
        --index-url "$PIP_INDEX_URL" \
        --find-links "$TORCH_FIND_LINKS" \
        --index-strategy unsafe-best-match \
        -r /app/requirements-serving.txt \
 && uv cache clean && rm -rf /root/.cache/uv

COPY . /app

# 构建期门禁：纯 Python 自检不过，镜像构建不出来。
RUN python _selftest.py && python _selftest_runtime.py

# 非 root。uid 固定 10001，挂宿主目录时权限可预期。
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

# 健康检查用 /healthz（它同时反映"引擎起来了"和"调度线程活着"）。
# 用容器自带的 python 发请求，不为了 curl 引入 apt 层（实测 apt 装 curl 要 281 秒）。
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://127.0.0.1:8000/healthz',timeout=4).status==200 else 1)"

# exec 形式：uvicorn 是 1 号进程，docker stop 的 SIGTERM 能直达，
# 触发 server.py 的优雅退出（停止接收新请求、等在跑的请求收尾）。
ENTRYPOINT ["python", "server.py"]
CMD ["--model", "/models/qwen", "--host", "0.0.0.0", "--port", "8000"]
