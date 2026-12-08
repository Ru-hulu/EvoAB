"""Shared Docker build network resolution for CLI, Studio and SDK image pulls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import os
import urllib.error
from urllib.parse import urlsplit, urlunsplit
import urllib.request

_log = logging.getLogger(__name__)

#: Host variables forwarded into image builds (package and model mirrors).
BUILD_VARIABLES: tuple[str, ...] = (
    "PIP_INDEX_URL",
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "HF_ENDPOINT",
    "UBUNTU_MIRROR",
)
#: Host proxy variables forwarded into image builds when the proxy is active or explicitly enabled.
PROXY_VARIABLES: tuple[str, ...] = (
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
)
_PROXY_URL_KEYS: tuple[str, ...] = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
)
#: Default mirrors used when neither a working host proxy nor direct Hugging Face access is available.
CHINA_MIRRORS: dict[str, str] = {
    "UBUNTU_MIRROR": "mirrors.tuna.tsinghua.edu.cn",
    "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "UV_DEFAULT_INDEX": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "HF_ENDPOINT": "https://hf-mirror.com",
}

_HTTPS_PROBE_URL = "https://huggingface.co/api/health"
_HTTP_PROBE_URL = "http://huggingface.co/api/health"
_PROBE_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class BuildNetwork:
    """Resolved network settings passed to ``docker build``."""

    mode: str
    label: str
    proxy_vars: dict[str, str]
    build_vars: dict[str, str]

    def docker_build_args(self) -> list[str]:
        arguments = ["--network", "host"]
        for key, value in self.proxy_vars.items():
            arguments += ["--build-arg", f"{key}={value}"]
        for key, value in self.build_vars.items():
            arguments += ["--build-arg", f"{key}={value}"]
        return arguments


def _parse_proxy(url: str):
    """Parse a full proxy URL or scheme-less authority; return ``None`` if unsafe or invalid."""
    text = url.strip()
    if not text or any(ch.isspace() for ch in text):
        return None
    has_scheme = "://" in text
    try:
        parsed = urlsplit(text if has_scheme else f"http://{text}")
        port = parsed.port
    except ValueError:
        return None
    if not parsed.hostname:
        return None
    if has_scheme and parsed.scheme.lower() not in ("http", "https"):
        return None
    return parsed, has_scheme, port


def _has_credentials(url: str) -> bool:
    """Return True when a proxy URL contains userinfo or unparseable '@' authority syntax."""
    info = _parse_proxy(url)
    if info is None:
        return "@" in url
    parsed, _has_scheme, _port = info
    return parsed.username is not None or parsed.password is not None


def _is_auto_probe_safe(url: str) -> bool:
    """Allow automatic probing only for valid proxies without embedded credentials."""
    info = _parse_proxy(url)
    if info is None:
        return False
    parsed, _has_scheme, _port = info
    return parsed.username is None and parsed.password is None


def _redact_proxy(url: str) -> str:
    """Remove any userinfo from a proxy URL or scheme-less authority for display."""
    info = _parse_proxy(url)
    if info is None:
        return "<redacted>"
    parsed, has_scheme, port = info
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{host}:{port}" if port is not None else host
    if has_scheme:
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    return netloc


class _ForcedProxyHandler(urllib.request.ProxyHandler):
    """Route probe requests through the candidate proxy, ignoring host ``no_proxy`` rules."""

    def proxy_open(self, req, proxy, type):
        orig_type = req.type
        info = _parse_proxy(proxy)
        if info is None:
            raise ValueError("invalid proxy URL")
        parsed, has_scheme, port = info
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("refusing to auto-probe proxy with embedded credentials")
        proxy_type = parsed.scheme.lower() if has_scheme else "http"
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        hostport = f"{host}:{port}" if port is not None else host
        req.set_proxy(hostport, proxy_type)
        if orig_type == proxy_type or orig_type == "https":
            return None
        return self.parent.open(req, timeout=req.timeout)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop on 3xx responses so HTTP proxy probes never follow redirects to HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _probe_hub(proxies: dict[str, str]) -> bool:
    if not proxies:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = _HTTPS_PROBE_URL
    elif "https" in proxies:
        if not _is_auto_probe_safe(proxies["https"]):
            return False
        opener = urllib.request.build_opener(_ForcedProxyHandler({"https": proxies["https"]}))
        url = _HTTPS_PROBE_URL
    elif "http" in proxies:
        if not _is_auto_probe_safe(proxies["http"]):
            return False
        opener = urllib.request.build_opener(_ForcedProxyHandler({"http": proxies["http"]}), _NoRedirectHandler())
        url = _HTTP_PROBE_URL
    else:
        return False

    request = urllib.request.Request(url, method="HEAD")
    try:
        with opener.open(request, timeout=_PROBE_TIMEOUT_S):
            return True
    except urllib.error.HTTPError as err:
        return url == _HTTP_PROBE_URL and 300 <= err.code < 400
    except Exception:
        return False


def _proxy_override(environ: Mapping[str, str]) -> bool | None:
    raw = (environ.get("EVOAB_CONTAINER_BUILD_PROXY") or "").strip()
    if not raw:
        return None
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise ValueError("EVOAB_CONTAINER_BUILD_PROXY must be '0' or '1'")


def _verified_scheme_vars(
    host_proxy: Mapping[str, str],
    scheme: str,
    probe: Callable[[dict[str, str]], bool],
) -> dict[str, str]:
    keys = (f"{scheme}_proxy", f"{scheme.upper()}_PROXY")
    cache: dict[str, bool] = {}
    verified: dict[str, str] = {}
    for key in keys:
        value = host_proxy.get(key)
        if not value or not _is_auto_probe_safe(value):
            continue
        if value not in cache:
            cache[value] = probe({scheme: value})
        if cache[value]:
            verified[key] = value
    return verified


def resolve_build_network(
    environ: Mapping[str, str] | None = None,
    *,
    probe: Callable[[dict[str, str]], bool] = _probe_hub,
) -> BuildNetwork:
    """Resolve proxy and mirror build arguments once for CLI, Studio and SDK.

    Precedence:
    1. Explicit ``BUILD_VARIABLES`` in ``environ`` are always kept.
    2. ``EVOAB_CONTAINER_BUILD_PROXY=1`` forwards host proxy variables; ``=0`` disables them.
    3. Otherwise, independently verify unauthenticated HTTPS and HTTP host proxies against
       Hugging Face and forward only the protocol proxies that passed; dead, bypassed, or
       credentialed proxies are not auto-forwarded.
    4. When no HTTPS proxy is forwarded and no explicit mirror override is set, probe direct
       access to Hugging Face and fall back to mainland China mirrors when unreachable, while
       preserving any verified HTTP proxy.
    """
    env = os.environ if environ is None else environ
    explicit_build = {key: env[key] for key in BUILD_VARIABLES if env.get(key)}
    host_proxy = {key: env[key] for key in PROXY_VARIABLES if env.get(key)}
    override = _proxy_override(env)

    forwarded_proxy: dict[str, str] = {}
    proxy_mode = False
    if override is True:
        if any(key in host_proxy for key in _PROXY_URL_KEYS):
            forwarded_proxy = host_proxy
            proxy_mode = True
            credentialed_keys = [
                key for key in _PROXY_URL_KEYS if key in host_proxy and _has_credentials(host_proxy[key])
            ]
            if credentialed_keys:
                _log.warning(
                    "EVOAB_CONTAINER_BUILD_PROXY=1 forwards %s with embedded credentials as docker build "
                    "arguments (visible in the host process list and potentially image build metadata).",
                    ", ".join(credentialed_keys),
                )
    elif override is None:
        verified_https = _verified_scheme_vars(host_proxy, "https", probe)
        verified_http = _verified_scheme_vars(host_proxy, "http", probe)
        if verified_https or verified_http:
            no_proxy = {key: host_proxy[key] for key in ("no_proxy", "NO_PROXY") if key in host_proxy}
            forwarded_proxy = {**verified_http, **verified_https, **no_proxy}
            proxy_mode = bool(verified_https)

    if proxy_mode:
        primary = (
            forwarded_proxy.get("https_proxy")
            or forwarded_proxy.get("HTTPS_PROXY")
            or forwarded_proxy.get("http_proxy")
            or forwarded_proxy.get("HTTP_PROXY")
            or next(iter(forwarded_proxy.values()))
        )
        return BuildNetwork(
            mode="proxy",
            label=f"host proxy ({_redact_proxy(primary)})",
            proxy_vars=forwarded_proxy,
            build_vars=explicit_build,
        )

    http_suffix = ""
    if forwarded_proxy:
        http_primary = (
            forwarded_proxy.get("http_proxy")
            or forwarded_proxy.get("HTTP_PROXY")
            or next(iter(forwarded_proxy.values()))
        )
        http_suffix = f"; HTTP proxy ({_redact_proxy(http_primary)})"

    if any(key in explicit_build for key in CHINA_MIRRORS):
        return BuildNetwork(
            mode="custom",
            label=f"configured package and model mirrors{http_suffix}",
            proxy_vars=forwarded_proxy,
            build_vars=explicit_build,
        )

    if probe({}):
        return BuildNetwork(
            mode="direct",
            label=f"public package and model hubs{http_suffix}",
            proxy_vars=forwarded_proxy,
            build_vars=explicit_build,
        )

    return BuildNetwork(
        mode="mirrors",
        label=f"mainland China mirrors (Tsinghua, hf-mirror){http_suffix}",
        proxy_vars=forwarded_proxy,
        build_vars={**CHINA_MIRRORS, **explicit_build},
    )
