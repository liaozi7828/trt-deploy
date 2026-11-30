# p6 服务的镜像。目标是"一条命令起来能 curl"，不是镜像体积最优。
#
# 构建（在 p6/ 下）：
#   docker build -t p6-serving:0.1 .
# 运行（模型从宿主机挂进去，镜像里不放权重）：
#   docker run --rm --gpus all -p 8000:8000 \
#       -v $HOME/models/Qwen2.5-0.5B-Instruct:/models/qwen:ro \
#       p6-serving:0.1
# 自检：
#   curl -s localhost:8000/healthz
#   curl -s localhost:8000/v1/stream -H 'content-type: application/json' \
#       -d '{"prompt_ids":[9,8,7,6],"max_new":8,"n":1}'
#
# 为什么要 CUDA 基础镜像：torch 的 cu124 轮子自带 CUDA runtime，
# 但 cuDNN / 驱动库仍需镜像里有匹配的 runtime。driver 由宿主机 --gpus 注入，
# 所以基础镜像的 CUDA 版本只要 >= 轮子要求的 minor 即可，不需要和宿主机完全一致。

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app

# 先装依赖再拷代码：改代码不会让依赖层失效。
COPY requirements-serving.txt /app/requirements-serving.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/requirements-serving.txt \
        --extra-index-url https://download.pytorch.org/whl/cu124

COPY . /app

# 非 root 运行。注意 --gpus all 时仍能拿到设备，只是没有特权操作权限。
RUN useradd -m -u 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

# 健康检查用 /healthz（它同时反映"引擎起来了"和"调度线程活着"）。
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

# exec 形式：让 uvicorn 成为 1 号进程，docker stop 能把 SIGTERM 直接送给它，
# 触发 server.py 里的优雅退出（停止接收新请求、等在跑的请求收尾）。
ENTRYPOINT ["python", "server.py"]
CMD ["--model", "/models/qwen", "--host", "0.0.0.0", "--port", "8000"]
