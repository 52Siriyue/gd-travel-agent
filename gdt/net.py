# 局域网地址查询：供启动横幅和手机访问提示使用
"""局域网地址：CLI 启动横幅和网页“手机访问”按钮都要用同一个。"""
from __future__ import annotations


def lan_ip() -> str:
    """取本机局域网 IP；取不到就退回 127.0.0.1。

    UDP connect 不发包，只借它让系统挑一张对外的网卡，比 gethostbyname 稳
    （后者在有虚拟网卡/多网段时经常给回 169.254 或 127.0.1.1）。
    """
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"
