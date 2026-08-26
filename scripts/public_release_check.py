#!/usr/bin/env python3
"""Audit files that could enter a public QuantFactorLab release."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


TEXT_SUFFIXES = {
    "",
    ".css",
    ".csv",
    ".gitignore",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
RAW_DATA_SUFFIXES = {".csv", ".feather", ".parquet", ".pickle", ".pkl", ".xls", ".xlsx"}
MODEL_SUFFIXES = {".ckpt", ".h5", ".joblib", ".model", ".onnx", ".pickle", ".pkl"}
CACHE_PARTS = {".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__", "htmlcov"}
PLACEHOLDERS = {
    "changeme",
    "example",
    "placeholder",
    "redacted",
    "str",
    "author_name",
    "default_author_name",
    "name",
    "姓名",
    "your_api_key",
    "your_token",
    "你的token",
}

SECRET_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("cloud_token", re.compile(r"\b(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
)
CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|password|secret|token|tushare[_-]?token)\b"
    r"\s*[:=]\s*[\"']([^\"']{8,})[\"']"
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
STUDENT_ID_PATTERN = re.compile(r"(?i)(?:学号|student[_ -]?id)\s*[:=：]\s*[\"']?(\d{6,20})")
PERSON_NAME_PATTERN = re.compile(r"(?i)(?:姓名|author[_ -]?name)\s*[:=：]\s*[\"']?([^\s,，\"']{2,40})")
PRIVATE_PATH_PATTERN = re.compile(r"(?:/Users/[^/\s\"']+|/home/[^/\s\"']+|[A-Za-z]:\\Users\\[^\\\s\"']+)")


@dataclass(frozen=True)
class Finding:
    """One sanitized public-release risk."""

    severity: str
    category: str
    location: str
    message: str
    recommendation: str


def _run_git(root: Path, arguments: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run one read-only Git command without invoking a shell."""

    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def candidate_files(root: Path) -> list[Path]:
    """Return tracked and non-ignored untracked files that could be published."""

    result = _run_git(root, ["ls-files", "--cached", "--others", "--exclude-standard", "-z"])
    if result.returncode != 0:
        raise RuntimeError(f"无法读取 Git 候选文件: {result.stderr.strip() or 'unknown git error'}")
    paths = [root / item for item in result.stdout.split("\0") if item]
    return sorted(path for path in paths if path.is_file() and ".git" not in path.parts)


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return (
        normalized in PLACEHOLDERS
        or normalized.startswith("<")
        or normalized.endswith(">")
        or normalized.startswith(("args.", "default_"))
        or (normalized and set(normalized) <= {"_", "-"})
    )


def _line_findings(line: str, location: str, *, scan_pattern_source: bool = True) -> list[Finding]:
    """Scan one text line and return findings without retaining matched values."""

    if "public-release-check: allow" in line:
        return []
    pattern_definition = "re.compile" in line
    if not scan_pattern_source and pattern_definition:
        return []
    findings: list[Finding] = []
    for category, pattern in SECRET_PATTERNS:
        if pattern.search(line):
            findings.append(
                Finding(
                    "blocking",
                    category,
                    location,
                    "检测到疑似凭据或私钥内容；报告已隐藏原值。",
                    "立即轮换凭据，并在公开前从当前文件和 Git 历史中清理。",
                )
            )
    credential = CREDENTIAL_ASSIGNMENT.search(line)
    if credential and not _is_placeholder(credential.group(1)) and "{" not in credential.group(1):
        findings.append(
            Finding(
                "blocking",
                "credential_assignment",
                location,
                "检测到疑似硬编码凭据；报告已隐藏原值。",
                "改用环境变量，并轮换可能已暴露的凭据。",
            )
        )
    for category, pattern, message in (
        ("email", EMAIL_PATTERN, "检测到邮箱地址。"),
        ("phone", PHONE_PATTERN, "检测到疑似中国大陆手机号。"),
        ("student_id", STUDENT_ID_PATTERN, "检测到疑似学号。"),
        ("personal_name", PERSON_NAME_PATTERN, "检测到疑似姓名字段。"),
        ("private_path", PRIVATE_PATH_PATTERN, "检测到用户目录绝对路径。"),
    ):
        if pattern_definition:
            continue
        matches = pattern.findall(line)
        if not matches:
            continue
        if category == "email" and all(
            str(value).lower().endswith(("@example.com", "@users.noreply.github.com")) for value in matches
        ):
            continue
        if category == "personal_name" and all(
            _is_placeholder(str(value)) or "{" in str(value) or "}" in str(value) for value in matches
        ):
            continue
        findings.append(
            Finding(
                "review",
                category,
                location,
                message + " 报告不展示原值。",
                "确认是否属于公开身份；不需要公开时删除或替换为占位符。",
            )
        )
    return findings


def _scan_text(path: Path, relative: Path) -> list[Finding]:
    """Scan one UTF-8-compatible text file."""

    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [
            Finding("blocking", "read_error", str(relative), f"无法读取候选文件: {exc}", "修复文件权限后重新运行。")
        ]
    if b"\x00" in raw[:4096]:
        return []
    text = raw.decode("utf-8", errors="replace")
    findings: list[Finding] = []
    private_path_test_sentinel = "/" + "Users/private/"
    for line_number, line in enumerate(text.splitlines(), start=1):
        if relative.parts[:1] == ("tests",) and (private_path_test_sentinel in line or '"secret"' in line):
            continue
        findings.extend(
            _line_findings(
                line,
                f"{relative}:{line_number}",
                scan_pattern_source=relative.as_posix() != "scripts/public_release_check.py",
            )
        )
    return findings


def _scan_docx(path: Path, relative: Path) -> list[Finding]:
    """Scan text-bearing XML inside a DOCX archive."""

    findings: list[Finding] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.startswith("word/") or not name.endswith(".xml"):
                    continue
                text = archive.read(name).decode("utf-8", errors="replace")
                findings.extend(_line_findings(text, f"{relative}!{name}"))
    except (OSError, zipfile.BadZipFile) as exc:
        findings.append(
            Finding(
                "blocking", "document_read_error", str(relative), f"无法检查 DOCX 内容: {exc}", "修复或移除损坏文档。"
            )
        )
    return findings


def scan_candidate_files(root: Path, files: Iterable[Path], large_binary_mb: int) -> list[Finding]:
    """Scan release-candidate files for secrets, private data, and repository noise."""

    findings: list[Finding] = []
    relative_paths: set[str] = set()
    for path in files:
        relative = path.relative_to(root)
        relative_text = relative.as_posix()
        relative_paths.add(relative_text)
        suffix = path.suffix.lower()
        if any(part in CACHE_PARTS for part in relative.parts):
            findings.append(
                Finding(
                    "blocking",
                    "cache",
                    relative_text,
                    "缓存文件可能进入公开提交。",
                    "从 Git 候选文件中移除并加入忽略规则。",
                )
            )
        if relative.parts[:1] == ("output",):
            findings.append(
                Finding(
                    "blocking",
                    "full_output",
                    relative_text,
                    "完整 output 结果不应进入公开仓库。",
                    "只保留经审计的聚合 Demo 证据。",
                )
            )
        if suffix in MODEL_SUFFIXES:
            findings.append(
                Finding(
                    "blocking",
                    "model_binary",
                    relative_text,
                    "检测到模型或序列化二进制文件。",
                    "移出 Git；公开模型时另行确认许可与安全边界。",
                )
            )
        if relative.parts[:1] == ("data",) and relative.parts[:2] != ("data", "demo") and suffix in RAW_DATA_SUFFIXES:
            findings.append(
                Finding(
                    "blocking",
                    "raw_market_data",
                    relative_text,
                    "检测到非 Demo 数据文件。",
                    "不得提交未经授权的原始行情。",
                )
            )
        if path.stat().st_size > large_binary_mb * 1024 * 1024:
            findings.append(
                Finding(
                    "blocking",
                    "large_binary",
                    relative_text,
                    f"文件超过公开仓库阈值 {large_binary_mb} MiB。",
                    "移出 Git、压缩或改用外部发布资产。",
                )
            )
        if suffix == ".docx":
            findings.extend(_scan_docx(path, relative))
        elif suffix == ".pdf":
            findings.append(
                Finding(
                    "review",
                    "binary_document_review",
                    relative_text,
                    "PDF 无法仅用标准库可靠检查全部文本和元数据。",
                    "公开前人工检查姓名、学号、邮箱、路径和数据许可。",
                )
            )
        elif suffix in TEXT_SUFFIXES and path.stat().st_size <= 5 * 1024 * 1024:
            findings.extend(_scan_text(path, relative))

    if not any(Path(path).name.lower().startswith("license") for path in relative_paths):
        findings.append(
            Finding(
                "review",
                "software_license",
                "repository root",
                "仓库尚未声明源代码的软件许可证。",
                "公开前选择并添加适合的 LICENSE；不要把软件许可与数据许可混为一谈。",
            )
        )
    if any(path.startswith("data/demo/") for path in relative_paths):
        readme = root / "data" / "demo" / "README.md"
        metadata = root / "data" / "demo" / "metadata.json"
        license_text = ""
        for path in (readme, metadata):
            if path.exists():
                license_text += path.read_text(encoding="utf-8", errors="replace").lower()
        if "synthetic" not in license_text and "合成" not in license_text:
            findings.append(
                Finding(
                    "blocking",
                    "demo_license",
                    "data/demo/",
                    "Demo 数据缺少明确的合成数据声明。",
                    "补充来源、生成方式和不得用于真实市场结论的说明。",
                )
            )
    if any(path.startswith("docs/results/") or path.startswith("docs/figures/") for path in relative_paths):
        findings.append(
            Finding(
                "review",
                "legacy_result_provenance",
                "docs/results/ and docs/figures/",
                "存在历史聚合结果；其 Real run 复权审计尚未关闭。",
                "保留时必须标记为历史诊断，不得作为已验证业绩，并人工确认数据许可。",
            )
        )
    return findings


def scan_git_history(root: Path) -> tuple[list[Finding], dict[str, object]]:
    """Scan textual Git diffs and author-email metadata without exposing values."""

    findings: list[Finding] = []
    log = _run_git(root, ["log", "--all", "--format=@@COMMIT:%H", "--no-ext-diff", "--unified=0", "--"])
    if log.returncode != 0:
        return (
            [
                Finding(
                    "review",
                    "history_scan",
                    "git history",
                    "无法扫描 Git 文本历史。",
                    "在公开前使用专用秘密扫描工具复核历史。",
                )
            ],
            {"text_history_scanned": False, "commit_count": 0},
        )
    current_commit = "unknown"
    current_path = "unknown"
    new_line = 0
    commits: set[str] = set()
    for line in log.stdout.splitlines():
        if line.startswith("@@COMMIT:"):
            current_commit = line.removeprefix("@@COMMIT:")
            commits.add(current_commit)
            continue
        if line.startswith("+++ b/"):
            current_path = line.removeprefix("+++ b/")
            continue
        if line.startswith("@@"):
            match = re.search(r"\+(\d+)", line)
            new_line = int(match.group(1)) if match else 0
            continue
        if line.startswith("+") and not line.startswith("+++"):
            location = f"history:{current_commit[:12]}:{current_path}:{new_line}"
            findings.extend(
                _line_findings(
                    line[1:], location, scan_pattern_source=current_path != "scripts/public_release_check.py"
                )
            )
            new_line += 1
        elif line and not line.startswith("-"):
            new_line += 1

    authors = _run_git(root, ["log", "--all", "--format=%H%x09%ae"])
    reviewed_emails: set[str] = set()
    if authors.returncode == 0:
        for row in authors.stdout.splitlines():
            commit, _, email = row.partition("\t")
            normalized = email.strip().lower()
            if not normalized or normalized in reviewed_emails or normalized.endswith("@users.noreply.github.com"):
                continue
            reviewed_emails.add(normalized)
            findings.append(
                Finding(
                    "review",
                    "git_author_email",
                    f"history:{commit[:12]}",
                    "Git 作者元数据包含非 noreply 邮箱；报告已隐藏地址。",
                    "确认该邮箱可公开；必要时按 GitHub 官方流程重写作者元数据。",
                )
            )
    return findings, {
        "text_history_scanned": True,
        "commit_count": len(commits),
        "binary_history_content_scanned": False,
        "author_email_count_requiring_review": len(reviewed_emails),
    }


def _deduplicate(findings: Iterable[Finding]) -> list[Finding]:
    """Remove repeated findings while preserving deterministic order."""

    unique = {
        (
            finding.severity,
            finding.category,
            finding.location,
            finding.message,
            finding.recommendation,
        ): finding
        for finding in findings
    }
    return sorted(unique.values(), key=lambda item: (item.severity != "blocking", item.category, item.location))


def _write_markdown(path: Path, report: dict[str, object]) -> None:
    """Write a human-readable report without secret values."""

    summary = report["summary"]
    findings = report["findings"]
    lines = [
        "# QuantFactorLab 公开发布检查",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 当前分支：`{report['git_branch']}`",
        f"- 候选文件：{summary['candidate_files']}",
        f"- 阻塞项：{summary['blocking']}",
        f"- 人工复核项：{summary['review']}",
        f"- 建议公开：{'是' if report['ready_for_public'] else '否'}",
        "",
        "报告只记录风险类别和位置，不保存疑似秘密或个人信息原值。脚本不会修改文件、Git 历史或仓库可见性。",
        "",
        "## 检查结果",
        "",
    ]
    if findings:
        lines.extend(["| 级别 | 类别 | 位置 | 说明 | 建议 |", "|---|---|---|---|---|"])
        for finding in findings:
            lines.append(
                "| {severity} | `{category}` | `{location}` | {message} | {recommendation} |".format(**finding)
            )
    else:
        lines.append("未发现阻塞项或人工复核项。")
    lines.extend(
        [
            "",
            "## 检查边界",
            "",
            "- 扫描范围为 Git 已跟踪文件和未被忽略的未跟踪文件。",
            "- 文本 Git diff 和作者邮箱元数据已检查；历史二进制内容仍需人工或专用工具复核。",
            "- 通过检查不等同于取得数据或软件公开许可。",
            "- 仓库可见性不会由本脚本修改。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_public_release_check(
    root: Path,
    output_json: Path,
    output_markdown: Path,
    *,
    large_binary_mb: int = 10,
    include_history: bool = True,
) -> dict[str, object]:
    """Run the public-release audit and write JSON and Markdown reports."""

    root = root.resolve()
    files = candidate_files(root)
    findings = scan_candidate_files(root, files, large_binary_mb)
    history_meta: dict[str, object] = {"text_history_scanned": False}
    if include_history:
        history_findings, history_meta = scan_git_history(root)
        findings.extend(history_findings)
    findings = _deduplicate(findings)
    blocking = sum(finding.severity == "blocking" for finding in findings)
    review = sum(finding.severity == "review" for finding in findings)
    branch_result = _run_git(root, ["branch", "--show-current"])
    branch = branch_result.stdout.strip() if branch_result.returncode == 0 else "unknown"
    report: dict[str, object] = {
        "schema_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_branch": branch or "detached",
        "ready_for_public": blocking == 0 and review == 0,
        "summary": {"candidate_files": len(files), "blocking": blocking, "review": review},
        "history_scan": history_meta,
        "findings": [asdict(finding) for finding in findings],
    }
    output_json = output_json if output_json.is_absolute() else root / output_json
    output_markdown = output_markdown if output_markdown.is_absolute() else root / output_markdown
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(output_markdown, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse public-release audit arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Repository root; defaults to the current directory."
    )
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/public_release_check.json"))
    parser.add_argument("--output-markdown", type=Path, default=Path("artifacts/public_release_check.md"))
    parser.add_argument("--large-binary-mb", type=int, default=10)
    parser.add_argument("--skip-history", action="store_true", help="Skip the read-only Git text-history scan.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    args = parse_args(argv)
    report = run_public_release_check(
        args.root,
        args.output_json,
        args.output_markdown,
        large_binary_mb=args.large_binary_mb,
        include_history=not args.skip_history,
    )
    summary = report["summary"]
    print(
        f"Public release check: candidate_files={summary['candidate_files']}, "
        f"blocking={summary['blocking']}, review={summary['review']}."
    )
    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_markdown}")
    return 1 if summary["blocking"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
