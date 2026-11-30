# p6 服务的镜像。目标是"一条命令起来能 curl"，不是镜像体积最优。
#
# 构建（在 p6/ 下）：
#   docker build -t p6-serving:0.1 .
# 运行（模型从宿主机挂进去，镜像里不放权重）：
#   docker run --rm --gpus all -p 8000:8000 \
#       -v $HOME/models/Qwen2.5-0.5B-Instruct:/models/qwen:ro \
#       p6-serving:0.1
# 没有 GPU / 没装 nvidia-container-toolkit 时的自检（服务会起来，但只是桩引擎）：
#   docker run --rm -p 8000:8000 p6-serving:0.1 --engine fake
#   curl -s localhost:8000/healthz
#   curl -s localhost:8000/v1/stream -H 'content-type: application/json' \
#       -d '{"prompt_ids":[9,8,7,6],"max_new":8,"n":1}'
#
# 为什么不用 nvidia/cuda 基础镜像：torch 的 cu128 轮子把 CUDA runtime、cuBLAS、
# cuDNN 全部打在 wheel 里（`torch/lib` 下那几个 GB），镜像里再放一层 CUDA 是重复的。
# 宿主机只需要驱动 + nvidia-container-toolkit，`--gpus all` 会把 /dev/nvidia* 和
# driver 的 libcuda.so 注入进来。基础镜像用 python:slim 反而更小、更好升。
#
# 版本必须和作者验证过的环境一致：torch 2.11.0+cu128 / triton 3.6.0 /
# fastapi 0.165 / python 3.12。换版本请重跑 `_w23_check.py` 与三层自检。

FROM python:3.12-slim

# 默认官方源；国内构建用 --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
# 覆盖（本机实测 PyPI 直连 ~65 KB/s，torch 那一层要 1 GB+）。
# 用 ARG 不用 ENV：ENV 会把源写进镜像，让镜像在别的网络里也"记住"一个地区镜像。
ARG PIP_INDEX_URL=https://pypi.org/simple

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# 先装依赖再拷代码：改代码不会让依赖层失效。
COPY requirements-serving.txt /app/requirements-serving.txt
RUN python -m pip install --index-url "$PIP_INDEX_URL" \
        -r /app/requirements-serving.txt \
        --extra-index-url https://download.pytorch.org/whl/cu128

COPY . /app

# 构建期就跑一遍纯 Python 自检：调度器/分配器/协议如果有问题，镜像根本构建不出来。
# 这一层不碰 GPU，所以在这个镜像里能跑（真 GPU 自检是 _selftest_kernel.py，要显卡）。
RUN python _selftest.py && python _selftest_runtime.py

# 非 root 运行。注意 --gpus all 时仍能拿到设备，只是没有特权操作权限。
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

# 健康检查用 /healthz（它同时反映"引擎起来了"和"调度线程活着"）。
# 用容器自带的 python 发请求，不为了 curl 引入 apt 层（本机实测 apt 装 curl 要 281 秒）。
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://127.0.0.1:8000/healthz',timeout=4).status==200 else 1)"

# exec 形式：让 uvicorn 成为 1 号进程，docker stop 能把 SIGTERM 直接送给它，
# 触发 server.py 里的优雅退出（停止接收新请求、等在跑的请求收尾）。
ENTRYPOINT ["python", "server.py"]
CMD ["--model", "/models/qwen", "--host", "0.0.0.0", "--port", "8000"]
