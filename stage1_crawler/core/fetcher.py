"""
足球分析工具 - HTTP Fetcher
提供统一的 HTTP 请求接口，处理编码、重试、反爬等。

性能优化：
- 使用 http.client + 线程级连接池，复用 TCP/TLS 连接（每请求省 ~200-500ms 握手）
- 重试次数 3 次，指数退避 + 抖动（0.5, 1.0, 2.0s），避免长时间空等
- 403/404/410 立即失败不重试
"""

import http.client
import threading
import time
import random
import gzip
import zlib
import re
import os
import shutil
import subprocess
from typing import Optional
from urllib.parse import urlparse

DEFAULT_TIMEOUT = 15
MAX_RETRIES = 3
RETRY_BASE_DELAY = 0.5  # 指数退避基数：0.5, 1.0, 2.0s

BASE_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Accept-Encoding': 'gzip, deflate',
    'Connection': 'keep-alive',
}

# 立即失败（不重试）的 HTTP 状态码
_FATAL_HTTP_CODES = (403, 404, 410)


class FetchError(Exception):
    """抓取错误"""
    pass


# ═══════════════════════════════════════════════════════════════
# 线程级连接池
# ═══════════════════════════════════════════════════════════════

_tls = threading.local()


def _get_connection(scheme: str, host: str, port: int, timeout: int = DEFAULT_TIMEOUT) -> http.client.HTTPConnection:
    """获取或创建线程级连接，复用 keep-alive 连接。"""
    if not hasattr(_tls, 'conns'):
        _tls.conns = {}
    key = (scheme, host, port, timeout)
    conn = _tls.conns.get(key)
    if conn is None:
        if scheme == 'https':
            conn = http.client.HTTPSConnection(host, port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        _tls.conns[key] = conn
    return conn


def _drop_connection(scheme: str, host: str, port: int):
    """丢弃损坏的连接，下次请求会自动创建新连接。"""
    if hasattr(_tls, 'conns'):
        keys = [key for key in _tls.conns if key[:3] == (scheme, host, port)]
        for key in keys:
            conn = _tls.conns.pop(key, None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


def close_all_connections():
    """关闭当前线程的所有缓存连接（线程池工作线程退出时可调用）。"""
    if hasattr(_tls, 'conns'):
        for conn in _tls.conns.values():
            try:
                conn.close()
            except Exception:
                pass
        _tls.conns = {}


# ═══════════════════════════════════════════════════════════════
# 核心请求
# ═══════════════════════════════════════════════════════════════

def _cookie_header(host: str) -> str:
    """返回当前线程为指定主机保存的简单 Cookie 头。"""
    jars = getattr(_tls, 'cookies', {})
    values = jars.get(host, {})
    return '; '.join(f'{name}={value}' for name, value in values.items())


def _store_response_cookies(host: str, response) -> None:
    """保存 Set-Cookie 的 name=value 部分，足以维持该站点的页面会话。"""
    headers = response.getheaders() if hasattr(response, 'getheaders') else []
    set_cookie_values = [value for name, value in headers if name.lower() == 'set-cookie']
    if not set_cookie_values:
        return
    if not hasattr(_tls, 'cookies'):
        _tls.cookies = {}
    host_jar = _tls.cookies.setdefault(host, {})
    for item in set_cookie_values:
        first = item.split(';', 1)[0].strip()
        if '=' not in first:
            continue
        name, value = first.split('=', 1)
        if name:
            host_jar[name] = value


def _do_request(
    url: str,
    referer: str,
    timeout: int,
    extra_headers: Optional[dict] = None,
) -> tuple:
    """
    执行单次请求，返回 (raw_bytes, content_encoding, content_type)。
    失败抛出 FetchError 或连接异常。
    """
    parsed = urlparse(url)
    scheme = parsed.scheme or 'https'
    host = parsed.hostname
    if not host:
        raise FetchError(f"无效 URL: {url}")
    port = parsed.port or (443 if scheme == 'https' else 80)
    path = parsed.path or '/'
    if parsed.query:
        path = f'{path}?{parsed.query}'

    headers = dict(BASE_HEADERS)
    headers['Referer'] = referer
    headers['Host'] = host
    cookies = _cookie_header(host)
    if cookies:
        headers['Cookie'] = cookies
    if extra_headers:
        supplied_cookie = extra_headers.get('Cookie')
        headers.update(extra_headers)
        if cookies and supplied_cookie:
            headers['Cookie'] = f'{cookies}; {supplied_cookie}'

    conn = _get_connection(scheme, host, port, timeout)
    try:
        conn.request('GET', path, headers=headers)
        resp = conn.getresponse()
    except (http.client.HTTPException, ConnectionError, OSError):
        # 连接可能已失效（keep-alive 被服务端关闭），丢弃后重试
        _drop_connection(scheme, host, port)
        raise

    try:
        _store_response_cookies(host, resp)
        status = resp.status
        # 必须读完 body 才能复用连接
        raw = resp.read()

        if status in _FATAL_HTTP_CODES:
            # 403/404/410: 立即失败，不重试
            raise FetchError(f"HTTP {status} for {url}")
        if status >= 400:
            # 非致命 4xx/5xx（如 443 限流、429 Too Many Requests、5xx）：
            # 抛出可重试异常，由上层 fetch() 退避重试
            _drop_connection(scheme, host, port)
            raise http.client.HTTPException(f"HTTP {status} for {url}")

        content_encoding = resp.getheader('Content-Encoding', '') or ''
        content_type = resp.getheader('Content-Type', '') or ''
        return raw, content_encoding, content_type
    except FetchError:
        raise
    except (http.client.HTTPException, ConnectionError, OSError):
        _drop_connection(scheme, host, port)
        raise
    finally:
        try:
            resp.close()
        except Exception:
            pass


def _curl_fetch_bytes(
    url: str,
    referer: str,
    timeout: int,
    extra_headers: Optional[dict] = None,
) -> bytes:
    """
    使用系统 curl 作为最后降级。

    Windows 10/11 自带 curl.exe，使用 Schannel TLS；当站点/WAF 主动断开
    Python http.client 的 TLS 连接时，这条路径通常仍能正常工作。
    """
    if os.getenv('FOOTBALL_DISABLE_CURL_FALLBACK', '').strip().lower() in {'1', 'true', 'yes'}:
        raise FetchError('curl fallback disabled by FOOTBALL_DISABLE_CURL_FALLBACK')

    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not curl:
        raise FetchError('system curl/curl.exe not found')

    headers = dict(BASE_HEADERS)
    headers['Referer'] = referer
    parsed = urlparse(url)
    cookies = _cookie_header(parsed.hostname or '')
    if cookies:
        headers['Cookie'] = cookies
    if extra_headers:
        supplied_cookie = extra_headers.get('Cookie')
        headers.update(extra_headers)
        if cookies and supplied_cookie:
            headers['Cookie'] = f'{cookies}; {supplied_cookie}'

    cmd = [
        curl,
        '--silent', '--show-error', '--location', '--fail', '--compressed', '--http1.1',
        '--connect-timeout', str(max(3, min(timeout, 15))),
        '--max-time', str(max(5, timeout)),
        '--retry', '2', '--retry-delay', '1', '--retry-all-errors',
    ]
    for name, value in headers.items():
        # curl 自己维护 Host；显式覆盖在代理环境中反而可能导致错误。
        if name.lower() == 'host':
            continue
        cmd.extend(['--header', f'{name}: {value}'])
    cmd.extend(['--url', url])

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(10, timeout * 3),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FetchError(f'curl fallback failed: {exc}') from exc

    if proc.returncode != 0:
        detail = proc.stderr.decode('utf-8', errors='replace').strip()
        raise FetchError(f'curl exit {proc.returncode}: {detail or "unknown error"}')
    if not proc.stdout:
        raise FetchError('curl returned an empty response')
    return proc.stdout


def _decompress(raw: bytes, content_encoding: str) -> bytes:
    """解压响应体"""
    if not content_encoding:
        return raw
    if content_encoding in ('gzip', 'x-gzip'):
        return gzip.decompress(raw)
    if content_encoding == 'deflate':
        try:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
        except zlib.error:
            return zlib.decompress(raw)
    return raw


def fetch(
    url: str,
    referer: str = 'https://live.titan007.com/',
    encoding: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = MAX_RETRIES,
    headers: Optional[dict] = None,
    allow_curl_fallback: bool = True,
    force_curl: bool = False,
) -> str:
    """
    抓取 URL 并返回解码后的文本

    Args:
        url: 目标 URL
        referer: Referer 头
        encoding: 强制编码（None 则自动检测）
        timeout: 超时秒数
        retries: 重试次数

    Returns:
        解码后的 HTML/文本
    """
    if force_curl:
        raw = _curl_fetch_bytes(url, referer, timeout, extra_headers=headers)
        if encoding:
            return raw.decode(encoding, errors='replace')
        detected = _detect_encoding(raw, '')
        return raw.decode(detected, errors='replace')

    last_error = None
    for attempt in range(retries):
        try:
            raw, content_encoding, content_type = _do_request(
                url, referer, timeout, extra_headers=headers
            )
            raw = _decompress(raw, content_encoding)

            if encoding:
                return raw.decode(encoding, errors='replace')
            detected = _detect_encoding(raw, content_type)
            return raw.decode(detected, errors='replace')

        except FetchError as e:
            # 404/410 是确定性不存在；403 常由当前直连出口的 WAF 产生，系统 curl
            # 可能通过用户配置的代理成功，因此允许进入 curl 降级。
            if allow_curl_fallback and 'HTTP 403 ' in str(e):
                last_error = e
                break
            raise
        except (http.client.HTTPException, ConnectionError, OSError) as e:
            last_error = e
        except Exception as e:
            last_error = e

        if attempt < retries - 1:
            delay = RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.25)
            time.sleep(delay)

    python_error = last_error
    if allow_curl_fallback:
        try:
            raw = _curl_fetch_bytes(url, referer, timeout, extra_headers=headers)
            if encoding:
                return raw.decode(encoding, errors='replace')
            detected = _detect_encoding(raw, '')
            return raw.decode(detected, errors='replace')
        except FetchError as curl_error:
            raise FetchError(
                f"Failed to fetch {url} after {retries} Python attempts "
                f"({python_error}); curl fallback also failed ({curl_error})"
            ) from curl_error

    raise FetchError(f"Failed to fetch {url} after {retries} attempts: {python_error}")


def fetch_bytes(
    url: str,
    referer: str = 'https://live.titan007.com/',
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = MAX_RETRIES,
    headers: Optional[dict] = None,
    allow_curl_fallback: bool = True,
) -> bytes:
    """抓取 URL 返回原始字节"""
    last_error = None
    for attempt in range(retries):
        try:
            raw, content_encoding, _ = _do_request(
                url, referer, timeout, extra_headers=headers
            )
            return _decompress(raw, content_encoding)
        except FetchError as e:
            if allow_curl_fallback and 'HTTP 403 ' in str(e):
                last_error = e
                break
            raise
        except (http.client.HTTPException, ConnectionError, OSError) as e:
            last_error = e
        except Exception as e:
            last_error = e

        if attempt < retries - 1:
            delay = RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.25)
            time.sleep(delay)

    python_error = last_error
    if allow_curl_fallback:
        try:
            return _curl_fetch_bytes(url, referer, timeout, extra_headers=headers)
        except FetchError as curl_error:
            raise FetchError(
                f"Failed to fetch {url} after {retries} Python attempts "
                f"({python_error}); curl fallback also failed ({curl_error})"
            ) from curl_error

    raise FetchError(f"Failed to fetch {url} after {retries} attempts: {python_error}")


def _detect_encoding(raw: bytes, content_type: str = '') -> str:
    """检测编码"""
    # 优先使用响应头
    match = re.search(r'charset=([\w\-]+)', content_type)
    if match:
        charset = match.group(1).lower()
        if charset in ('gbk', 'gb2312', 'gb18030'):
            return 'gbk'
        return charset

    # 检查 BOM
    if raw.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    if raw.startswith(b'\xff\xfe'):
        return 'utf-16-le'

    # 检查 HTML meta 标签
    head = raw[:2048]
    if b'charset=' in head:
        match = re.search(rb'charset=([\w\-]+)', head)
        if match:
            charset = match.group(1).decode('ascii').lower()
            if charset in ('gbk', 'gb2312', 'gb18030'):
                return 'gbk'
            return charset

    # 尝试 UTF-8
    try:
        raw.decode('utf-8')
        return 'utf-8'
    except UnicodeDecodeError:
        pass

    # 回退到 GBK（球探网常用）
    return 'gbk'
