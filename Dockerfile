# 粤游通 云部署镜像
FROM python:3.13-slim

WORKDIR /app

# 依赖（利用缓存分层）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir qrcode playwright \
    || pip install --no-cache-dir -r requirements.txt qrcode
# PDF导出用的 Chromium（体积较大，不需要PDF可注释掉下面两行）
RUN playwright install chromium --with-deps || playwright install chromium || echo "chromium可选"

COPY . .

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
EXPOSE 8000

# kb/orders/output 需要持久化：docker run 时 -v 挂载
VOLUME ["/app/kb", "/app/orders", "/app/output"]

CMD ["python", "main.py", "web"]
