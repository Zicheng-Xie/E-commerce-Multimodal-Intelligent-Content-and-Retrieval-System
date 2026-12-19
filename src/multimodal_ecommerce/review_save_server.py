"""Loopback-only, capability-scoped CSV saving for one frozen human review packet."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import secrets
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from multimodal_ecommerce.safety import PROJECT_ROOT

REVIEW_ROOT = PROJECT_ROOT / (
    "artifacts/module2_selected_runtime_20261110/ecommerce_expansion_20261213/"
    "relevance_assessment/paired_precision"
)

FIELDS = [
    "task_id",
    "reviewer_type",
    "reviewer",
    "reviewed_at",
    "human_grade",
    "reason",
]


def validate_rows(rows: list, allowed: list[str]) -> dict:
    """Validate only explicit human answers belonging to the selected batch.

    Args:
        rows: Posted or existing CSV records.
        allowed: Frozen batch task identities.

    Returns:
        Answers keyed by unique task ID.

    Raises:
        ValueError: A record is malformed, incomplete or outside the batch.
    """
    if not isinstance(rows, list) or len(rows) > len(allowed):
        raise ValueError("答案数量超出本批范围")
    result = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != set(FIELDS)
            or any(
                not isinstance(v, str) or not v.strip() or len(v) > 5000
                for v in row.values()
            )
        ):
            raise ValueError("答案身份重复、不属于本批或必填字段不完整")
        if (
            row["task_id"] not in allowed
            or row["task_id"] in result
            or row["reviewer_type"] != "human"
            or row["human_grade"] not in {"0", "1", "uncertain"}
        ):
            raise ValueError("答案身份或人工作答声明无效")
        if datetime.fromisoformat(row["reviewed_at"]).tzinfo is None:
            raise ValueError("审核时间必须包含时区")
        result[row["task_id"]] = row
    return result


class ReviewStore:
    """Merge human exports into an exact batch filename, never arbitrary paths."""

    def __init__(self, folder: Path, batches: dict[str, list[str]]) -> None:
        """Bind an existing real answers directory and immutable batch identities.

        Args:
            folder: Exact answers directory chosen by the project workflow.
            batches: Allowed filenames and their task identities.

        Raises:
            ValueError: The output directory or filename namespace is invalid.
        """
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("指定 answers 目录必须存在且不能是符号链接")
        if any(
            Path(name).name != name or not name.endswith(".csv") for name in batches
        ):
            raise ValueError("无效批次文件名")
        self.folder = folder.resolve()
        self.batches = batches
        self.lock = threading.RLock()

    def read(self, filename: str) -> dict:
        """Read only a known batch, rejecting links and malformed previous answers.

        Args:
            filename: Exact frozen batch filename.

        Returns:
            Validated saved answers keyed by task identity.

        Raises:
            ValueError: The batch or existing answer file is invalid.
        """
        if filename not in self.batches:
            raise ValueError("未知批次文件")
        with self.lock:
            target = self.folder / filename
            if target.is_symlink():
                raise ValueError("不能覆盖符号链接")
            if not target.exists():
                return {}
            with target.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != FIELDS:
                    raise ValueError("已有 CSV 格式不匹配，未覆盖")
                return validate_rows(list(reader), self.batches[filename])

    def save(self, filename: str, rows: list) -> dict:
        """Atomically merge exports while retaining newer and omitted saved rows.

        Args:
            filename: Exact allowlisted batch CSV name.
            rows: Explicit completed human judgments.

        Returns:
            Committed filename, total answers and checksum after disk readback.

        Raises:
            ValueError: Batch identity, timestamp conflicts or existing CSV are invalid.
        """
        if filename not in self.batches:
            raise ValueError("只允许保存本审核任务的指定批次文件")
        incoming = validate_rows(rows, self.batches[filename])
        if not incoming:
            raise ValueError("尚无完整答案可保存")
        with self.lock:
            target = self.folder / filename
            merged = self.read(filename)
            for tid, row in incoming.items():
                previous = merged.get(tid)
                if previous:
                    elapsed = (
                        datetime.fromisoformat(row["reviewed_at"])
                        - datetime.fromisoformat(previous["reviewed_at"])
                    ).total_seconds()
                    if elapsed < 0:
                        continue
                    if elapsed == 0 and previous != row:
                        raise ValueError(
                            "相同时间的答案有冲突，未覆盖；请重新确认判断后导出"
                        )
                merged[tid] = row
            content = io.StringIO(newline="")
            writer = csv.DictWriter(content, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(
                merged[tid] for tid in self.batches[filename] if tid in merged
            )
            raw = ("\ufeff" + content.getvalue()).encode("utf-8")
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=self.folder, prefix=".review-", suffix=".tmp", delete=False
                ) as handle:
                    temporary = Path(handle.name)
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            if target.read_bytes() != raw:
                raise OSError("保存后校验失败，请保留页面并重试")
            return {
                "saved": True,
                "filename": filename,
                "count": len(merged),
                "preserved_newer": sum(
                    merged[tid] != row for tid, row in incoming.items()
                ),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }


def allowed_origin(origin: str | None, port: int) -> bool:
    """Allow file review pages and local editor views only with a capability key.

    Args:
        origin: Browser-supplied Origin header.
        port: Local review-save listener port.

    Returns:
        Whether this origin may attempt capability-authenticated saving.
    """
    return origin in {"null", f"http://127.0.0.1:{port}"} or bool(
        origin and urlsplit(origin).scheme == "vscode-webview"
    )


class ReviewSaveServer(ThreadingHTTPServer):
    """Expose no files; accept bounded, authenticated exports on loopback only."""

    def __init__(
        self, address: tuple[str, int], store: ReviewStore, token: str
    ) -> None:
        """Bind the save capability to one answers folder.

        Args:
            address: Loopback listener address.
            store: Frozen task-aware CSV writer.
            token: Unguessable capability embedded only in the local review asset.

        Raises:
            ValueError: A non-loopback address or missing capability is provided.
        """
        if address[0] != "127.0.0.1" or len(token) < 24:
            raise ValueError("需要回环地址及保存凭证")
        self.store = store
        self.token = token
        super().__init__(address, ReviewSaveHandler)


class ReviewSaveHandler(BaseHTTPRequestHandler):
    """Serve health and export responses without disclosing the save capability."""

    server: ReviewSaveServer

    def respond(self, status: int, value: dict) -> None:
        """Send bounded JSON and origin-specific CORS headers.

        Args:
            status: HTTP response status.
            value: JSON response body.
        """
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        origin = self.headers.get("Origin")
        if allowed_origin(origin, self.server.server_port):
            self.send_header("Access-Control-Allow-Origin", origin or "")
            self.send_header("Vary", "Origin")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # pylint: disable=invalid-name
        """Permit only the headers required by a task-scoped file-page export."""
        if self.path not in {"/export", "/health"} or not allowed_origin(
            self.headers.get("Origin"), self.server.server_port
        ):
            self.respond(403, {"error": "来源不允许"})
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
        self.send_header(
            "Access-Control-Allow-Methods", "GET" if self.path == "/health" else "POST"
        )
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Review-Key")
        if self.headers.get("Access-Control-Request-Private-Network") == "true":
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def authenticated(self) -> bool:
        """Validate host, origin and capability without touching any answer files.

        Returns:
            Whether this request is authorized for this listener.
        """
        return (
            self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
            and (
                self.command == "GET"
                or allowed_origin(self.headers.get("Origin"), self.server.server_port)
            )
            and secrets.compare_digest(
                self.headers.get("X-Review-Key", ""), self.server.token
            )
        )

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Report readiness to the task installer without serving local assets."""
        if self.path != "/health" or not self.authenticated():
            self.respond(403, {"error": "未授权"})
            return
        self.respond(200, {"ready": True})

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Save only authenticated, bounded JSON exports for known batches."""
        if self.path != "/export" or not self.authenticated():
            self.respond(403, {"error": "保存来源或凭证不正确"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= 262144
                or self.headers.get("Content-Type") != "application/json"
            ):
                raise ValueError("请求格式无效")
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict) or set(value) != {"filename", "rows"}:
                raise ValueError("请求字段无效")
            self.respond(200, self.server.store.save(value["filename"], value["rows"]))
        except (ValueError, OSError, TypeError) as error:
            self.respond(400, {"error": str(error)})

    # Keep the standard-library override's parameter name.
    # pylint: disable=redefined-builtin
    def log_message(self, format: str, *args: object) -> None:
        """Keep capabilities and personal human judgments out of access logs.

        Args:
            format: Standard server log format.
            *args: Standard server log arguments.
        """
