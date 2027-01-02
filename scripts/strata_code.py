#!/usr/bin/env python3
"""
StrataCode — Zero-Dependency Local Coding Agent Harness for StrataMoE.

A Claude-Code-style interactive & headless terminal coding agent purpose-built
for local 8 GB+ laptops running StrataMoE (`Qwen3.6-35B-A3B`, `Kvark-Sparkle-2.2`,
`Qwen3-Coder-Next`, `Gemma 4`, `GLM-4.7-Flash`, etc.):

  - Compact, byte-stable system prompt (~450 tokens) + CLAUDE.md/AGENTS.md/STRATA.md loader
    designed to keep llama-server KV + DeltaNet prefix cache near 95-100% hit rate
  - 6 native structured tools: read_file, edit_file, write_file, list_files, grep_search, run_bash
  - Interactive permission prompts ([y]es / [n]o / [a]lways / [!]yolo) + unified diff previews + /undo
  - Two-stage context management: soft observation masking (65%) + structured LLM /compact (80%)
  - Live streaming output (dimmed thinking + content), Ctrl+C safe turn cancel, and per-turn
    context/KV-cache/TPS telemetry bar
  - Auto-attaches to a running `stratamoe serve` or auto-launches `stratamoe serve --agent`
"""

from __future__ import annotations

import argparse
import ctypes
import difflib
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import readline  # noqa: F401 (enables line editing & history in input())
except ImportError:
    pass

IS_WINDOWS = (sys.platform == "win32")
IS_MACOS   = (sys.platform == "darwin")

if IS_WINDOWS:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        _k32 = ctypes.windll.kernel32
        _h_out = _k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        _mode = ctypes.c_uint32(0)
        if _k32.GetConsoleMode(_h_out, ctypes.byref(_mode)):
            _k32.SetConsoleMode(_h_out, _mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass

# ---------------------------------------------------------------------------
# ANSI Styling (auto-disabled if not a TTY)
# ---------------------------------------------------------------------------
IS_TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if IS_TTY else text


def bold(s: str) -> str:   return _c("1", s)
def dim(s: str) -> str:    return _c("2", s)
def red(s: str) -> str:    return _c("31", s)
def green(s: str) -> str:  return _c("32", s)
def yellow(s: str) -> str: return _c("33", s)
def blue(s: str) -> str:   return _c("34", s)
def cyan(s: str) -> str:   return _c("36", s)


# ---------------------------------------------------------------------------
# Tool Definitions (OpenAI function-calling schema, compact for fast prefill)
# ---------------------------------------------------------------------------
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file with line numbers. Use start_line/end_line for large files (max 250 lines/call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default start+199)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique string in an existing file. Always read_file first to match exact whitespace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path"},
                    "old_string": {"type": "string", "description": "Exact contiguous text to replace (must appear once unless replace_all=true)"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or completely overwrite an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace matching an optional glob pattern (skips .git, build, node_modules, .venv).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory (default '.')"},
                    "pattern": {"type": "string", "description": "Glob pattern like '*.py' or '*test*' (default '*')"},
                    "max_results": {"type": "integer", "description": "Max entries to return (default 80)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex or literal string across workspace files with file:line matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern"},
                    "path": {"type": "string", "description": "Relative file or directory (default '.')"},
                    "file_glob": {"type": "string", "description": "Optional filename glob filter, e.g. '*.cpp'"},
                    "max_results": {"type": "integer", "description": "Max matching lines (default 40)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a shell command in the workspace root (for tests, builds, git, linters). Output is truncated safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60, max 300)"},
                },
                "required": ["command"],
            },
        },
    },
]

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "build", "dist",
    ".mypy_cache", ".pytest_cache", ".cache", "target", "third_party",
}

SAFE_READONLY_CMD_RE = re.compile(
    r"^\s*(git\s+(status|diff|log|branch|show|rev-parse)\b|ls\b|pwd\b|wc\b|head\b|tail\b|cat\b|file\b|which\b|uname\b|free\b|df\b)"
)

MAX_READ_LINES = 250
MAX_READ_CHARS = 12000
MAX_BASH_CHARS = 6000


def truncate_head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.65)
    tail = limit - head - 80
    omitted = len(text) - head - max(0, tail)
    return text[:head] + f"\n\n... [{omitted:,} chars omitted to preserve context window] ...\n\n" + (text[-tail:] if tail > 0 else "")


def render_diff(path_rel: str, old_text: str, new_text: str, max_lines: int = 45) -> str:
    lines = list(difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{path_rel}",
        tofile=f"b/{path_rel}",
        n=2,
    ))
    out = []
    for i, ln in enumerate(lines):
        if i >= max_lines:
            out.append(dim(f"... (+{len(lines) - max_lines} more diff lines)"))
            break
        ln_s = ln.rstrip("\n")
        if ln_s.startswith("+++") or ln_s.startswith("---"):
            out.append(bold(ln_s))
        elif ln_s.startswith("@@"):
            out.append(cyan(ln_s))
        elif ln_s.startswith("+"):
            out.append(green(ln_s))
        elif ln_s.startswith("-"):
            out.append(red(ln_s))
        else:
            out.append(dim(ln_s))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Workspace Tools & Permission / Undo Manager
# ---------------------------------------------------------------------------
class ToolRunner:
    def __init__(self, workspace: Path, yolo: bool = False):
        self.root = workspace.resolve()
        self.yolo = yolo
        self.approved_prefixes = set()
        self.undo_stack = []  # list of (Path, existed: bool, prev_bytes: bytes | None)
        self.modified_files = []

    def _resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve() if not os.path.isabs(rel) else Path(rel).resolve()
        try:
            p.relative_to(self.root)
        except ValueError:
            raise ValueError(f"Path '{rel}' escapes workspace root '{self.root}'")
        return p

    def _confirm(self, action_desc: str, cmd_key: str = "") -> bool:
        if self.yolo:
            return True
        if cmd_key and cmd_key in self.approved_prefixes:
            return True
        if not sys.stdin.isatty():
            return False
        print(yellow(f"\n[Permission] {action_desc}"))
        while True:
            try:
                ans = input(yellow("  Allow? [y]es / [n]o / [a]lways (session) / [!]yolo-all: ")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if ans in ("y", "yes", ""):
                return True
            if ans in ("n", "no"):
                return False
            if ans in ("a", "always") and cmd_key:
                self.approved_prefixes.add(cmd_key)
                return True
            if ans in ("!", "yolo"):
                self.yolo = True
                print(dim("  Auto-approve enabled for this session (toggle with /yolo)."))
                return True

    def undo_last(self) -> str:
        if not self.undo_stack:
            return "Nothing to undo."
        path, existed, prev = self.undo_stack.pop()
        rel = str(path.relative_to(self.root))
        if existed and prev is not None:
            path.write_bytes(prev)
            return f"Reverted {rel} to previous contents."
        if path.exists():
            path.unlink()
        return f"Removed newly created file {rel}."

    def execute(self, name: str, args: dict) -> tuple[str, str]:
        """Return (tool_result_text, compact_stub_for_microcompaction)."""
        try:
            if name == "read_file":
                return self._read_file(args)
            if name == "edit_file":
                return self._edit_file(args)
            if name == "write_file":
                return self._write_file(args)
            if name == "list_files":
                return self._list_files(args)
            if name == "grep_search":
                return self._grep_search(args)
            if name == "run_bash":
                return self._run_bash(args)
            return f"Error: unknown tool '{name}'", f"[unknown tool {name}]"
        except Exception as e:
            return f"Error in {name}: {e}", f"[error in {name}: {e}]"

    def _read_file(self, args: dict) -> tuple[str, str]:
        rel = args.get("path", "")
        p = self._resolve(rel)
        if not p.exists():
            return f"Error: file not found: {rel}", f"[read_file {rel}: not found]"
        if p.is_dir():
            return f"Error: '{rel}' is a directory; use list_files.", f"[read_file {rel}: is dir]"
        raw = p.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        total = len(lines)
        start = max(1, int(args.get("start_line") or 1))
        end_req = int(args.get("end_line") or (start + 199))
        end = min(total, start + MAX_READ_LINES - 1, max(start, end_req))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        body = "\n".join(numbered)
        if len(body) > MAX_READ_CHARS:
            body = truncate_head_tail(body, MAX_READ_CHARS)
        hdr = f"File: {rel} (lines {start}-{end} of {total})"
        if end < total:
            hdr += f" — call read_file with start_line={end + 1} for more"
        return f"{hdr}\n{body}", f"[compacted: read_file {rel} lines {start}-{end}/{total} — re-read if needed]"

    def _edit_file(self, args: dict) -> tuple[str, str]:
        rel = args.get("path", "")
        old_s = args.get("old_string", "")
        new_s = args.get("new_string", "")
        replace_all = bool(args.get("replace_all", False))
        p = self._resolve(rel)
        if not p.exists():
            return f"Error: file not found: {rel}", f"[edit_file {rel}: not found]"
        if not old_s:
            return "Error: old_string must be non-empty.", "[edit_file: empty old_string]"
        prev_text = p.read_text(encoding="utf-8")
        count = prev_text.count(old_s)
        if count == 0:
            return f"Error: old_string not found in {rel}. Read the file again and match exact indentation.", f"[edit_file {rel}: target not found]"
        if count > 1 and not replace_all:
            return f"Error: old_string matched {count} times in {rel}. Add more surrounding lines or pass replace_all=true.", f"[edit_file {rel}: ambiguous]"
        new_text = prev_text.replace(old_s, new_s) if replace_all else prev_text.replace(old_s, new_s, 1)
        diff_view = render_diff(rel, prev_text, new_text)
        print("\n" + diff_view)
        if not self._confirm(f"Apply edit to {rel}?", cmd_key="edit_file"):
            return "User declined this file edit.", f"[edit_file {rel}: declined]"
        self.undo_stack.append((p, True, prev_text.encode("utf-8")))
        p.write_text(new_text, encoding="utf-8")
        if rel not in self.modified_files:
            self.modified_files.append(rel)
        n_rep = count if replace_all else 1
        return f"Edited {rel} ({n_rep} replacement{'s' if n_rep != 1 else ''}).", f"[edited {rel} ({n_rep}x)]"

    def _write_file(self, args: dict) -> tuple[str, str]:
        rel = args.get("path", "")
        content = args.get("content", "")
        p = self._resolve(rel)
        existed = p.exists()
        prev_bytes = p.read_bytes() if existed else None
        if existed:
            prev_text = prev_bytes.decode("utf-8", errors="replace")
            print("\n" + render_diff(rel, prev_text, content))
        else:
            preview = "\n".join(content.splitlines()[:25])
            print(green(f"\n+++ New file {rel} ({len(content.splitlines())} lines)\n") + dim(preview))
        if not self._confirm(f"{'Overwrite' if existed else 'Create'} {rel}?", cmd_key="write_file"):
            return "User declined write_file.", f"[write_file {rel}: declined]"
        p.parent.mkdir(parents=True, exist_ok=True)
        self.undo_stack.append((p, existed, prev_bytes))
        p.write_text(content, encoding="utf-8")
        if rel not in self.modified_files:
            self.modified_files.append(rel)
        return f"Wrote {rel} ({len(content.splitlines())} lines, {len(content)} bytes).", f"[wrote {rel} ({len(content.splitlines())} lines)]"

    def _list_files(self, args: dict) -> tuple[str, str]:
        rel = args.get("path") or "."
        pattern = args.get("pattern") or "*"
        max_res = min(200, max(1, int(args.get("max_results") or 80)))
        base = self._resolve(rel)
        if not base.exists():
            return f"Error: directory not found: {rel}", f"[list_files {rel}: not found]"
        hits = []
        truncated = False
        for cur, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(files):
                full = Path(cur) / fn
                rpath = str(full.relative_to(self.root))
                if fnmatch.fnmatch(fn, pattern) or fnmatch.fnmatch(rpath, pattern):
                    hits.append(rpath)
                    if len(hits) >= max_res:
                        truncated = True
                        break
            if truncated:
                break
        out = "\n".join(hits) if hits else "(no matching files)"
        if truncated:
            out += f"\n... (truncated at {max_res} entries; narrow path or pattern)"
        return out, f"[compacted: list_files {rel}/{pattern} ({len(hits)} files)]"

    def _grep_search(self, args: dict) -> tuple[str, str]:
        pattern = args.get("pattern", "")
        rel = args.get("path") or "."
        fglob = args.get("file_glob")
        max_res = min(100, max(1, int(args.get("max_results") or 40)))
        target = self._resolve(rel)
        if not target.exists():
            return f"Error: path not found: {rel}", f"[grep {pattern}: path not found]"
        if not pattern:
            return "Error: empty search pattern", "[grep: empty pattern]"

        rg = shutil.which("rg")
        grep_bin = None if rg else shutil.which("grep")

        if rg or grep_bin:
            if rg:
                cmd = [rg, "-n", "--no-heading", "--color=never", "-m", str(max_res)]
                for sd in SKIP_DIRS:
                    cmd += ["--glob", f"!{sd}/**"]
                if fglob:
                    cmd += ["--glob", fglob]
                cmd += [pattern, str(target)]
            else:
                cmd = [grep_bin, "-rn", "-E", pattern, str(target)]
                for sd in SKIP_DIRS:
                    cmd += [f"--exclude-dir={sd}"]
                if fglob:
                    cmd += [f"--include={fglob}"]
            proc = subprocess.run(
                cmd, cwd=self.root, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=20,
            )
            if proc.returncode == 2 and proc.stderr and not proc.stdout.strip():
                err = proc.stderr.strip().splitlines()[0]
                return f"Error in grep_search: {err}", f"[grep '{pattern}': error]"
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            root_prefix = str(self.root) + os.sep
            root_prefix_posix = str(self.root).replace("\\", "/") + "/"
            cleaned = []
            for ln in lines[:max_res]:
                if ln.startswith(root_prefix):
                    ln = ln[len(root_prefix):]
                elif ln.startswith(root_prefix_posix):
                    ln = ln[len(root_prefix_posix):]
                cleaned.append(ln)
            more = max(0, len(lines) - max_res)
        else:
            # Pure-Python fallback (e.g. standard Windows without rg/grep installed)
            try:
                rx = re.compile(pattern)
            except re.error as e:
                return f"Error: invalid regex '{pattern}': {e}", f"[grep '{pattern}': invalid regex]"

            def _iter_files():
                if target.is_file():
                    yield target
                    return
                for cur, dirs, files in os.walk(target):
                    dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
                    for fn in sorted(files):
                        yield Path(cur) / fn

            matches = []
            more_found = False
            for fpath in _iter_files():
                try:
                    rpath = str(fpath.relative_to(self.root))
                except ValueError:
                    rpath = str(fpath)
                if fglob and not (fnmatch.fnmatch(fpath.name, fglob) or fnmatch.fnmatch(rpath.replace("\\", "/"), fglob)):
                    continue
                try:
                    if fpath.stat().st_size > 10 * 1024 * 1024:
                        continue
                    with open(fpath, "rb") as fb:
                        sample = fb.read(4096)
                        if b"\x00" in sample:
                            continue
                    with open(fpath, "r", encoding="utf-8", errors="replace") as ft:
                        for lineno, line in enumerate(ft, 1):
                            if rx.search(line):
                                if len(matches) >= max_res:
                                    more_found = True
                                    break
                                matches.append(f"{rpath}:{lineno}:{line.rstrip()}")
                except OSError:
                    continue
                if more_found:
                    break
            cleaned = matches
            more = 1 if more_found else 0

        out = "\n".join(cleaned) if cleaned else "(no matches)"
        if more:
            suffix = f"+{more} more" if (rg or grep_bin) else "more"
            out += f"\n... ({suffix} matches; narrow path or pattern)"
        out = truncate_head_tail(out, MAX_READ_CHARS)
        return out, f"[compacted: grep '{pattern}' in {rel} ({len(cleaned)} matches)]"

    def _run_bash(self, args: dict) -> tuple[str, str]:
        command = args.get("command", "").strip()
        timeout = min(300, max(5, int(args.get("timeout") or 60)))
        if not command:
            return "Error: empty command", "[run_bash: empty]"
        # Auto-allow simple read-only inspection commands without noisy prompts
        is_safe_ro = bool(SAFE_READONLY_CMD_RE.match(command)) and not any(
            tok in command for tok in ("&&", "||", ";", "|", ">", "<", "$(", "`")
        )
        cmd_head = command.split()[0]
        if not is_safe_ro:
            if not self._confirm(f"Run shell command: {bold(command)}", cmd_key=f"bash:{cmd_head}"):
                return "User declined running this shell command.", f"[run_bash declined: {command[:50]}]"
        if IS_WINDOWS:
            ps = shutil.which("powershell") or shutil.which("pwsh")
            shell_cmd = [ps, "-NoProfile", "-Command", command] if ps else ["cmd", "/c", command]
        else:
            shell_cmd = ["bash", "-lc", command]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                shell_cmd,
                cwd=self.root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            dt = time.monotonic() - t0
            combined = ""
            if proc.stdout:
                combined += proc.stdout
            if proc.stderr:
                combined += ("\n--- stderr ---\n" if combined else "") + proc.stderr
            combined = truncate_head_tail(combined.strip(), MAX_BASH_CHARS)
            res = f"exit_code={proc.returncode} ({dt:.1f}s)\n{combined or '(no output)'}"
            return res, f"[compacted: bash `{command[:60]}` -> exit {proc.returncode}]"
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s", f"[bash timeout: {command[:50]}]"


# ---------------------------------------------------------------------------
# Project Context & System Prompt Builder (Byte-Stable for 100% KV Prefix Hit)
# ---------------------------------------------------------------------------
def build_system_prompt(workspace: Path) -> tuple[str, list[str]]:
    loaded_docs = []
    project_notes = []
    for cand in ("STRATA.md", "CLAUDE.md", "AGENTS.md"):
        p = workspace / cand
        if p.exists() and p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                if len(txt) > 5000:
                    txt = txt[:5000] + "\n... [truncated]"
                project_notes.append(f"## Project Instructions ({cand})\n{txt}")
                loaded_docs.append(cand)

    # Compact static repo snapshot (top-level entries + git branch)
    top_entries = sorted(
        e.name + ("/" if e.is_dir() else "")
        for e in workspace.iterdir()
        if e.name not in SKIP_DIRS and not e.name.startswith(".")
    )[:40]
    branch = ""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=workspace, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except Exception:
        pass

    sys_parts = [
        "You are StrataCode, a concise, expert local software-engineering agent running in the user's terminal.",
        f"Workspace: {workspace.name}" + (f" (git branch: {branch})" if branch else ""),
        "Top-level files: " + (", ".join(top_entries) if top_entries else "(empty)"),
        (
            "Operating rules:\n"
            "1. Inspect real files with read_file/grep_search/list_files before editing or making claims.\n"
            "2. Prefer targeted edit_file changes over rewriting whole files.\n"
            "3. Verify code edits with run_bash (tests/linters/builds) when appropriate.\n"
            "4. Keep explanations concise and cite exact file paths and line numbers."
        ),
    ]
    if project_notes:
        sys_parts.extend(project_notes)
    return "\n\n".join(sys_parts), loaded_docs


# ---------------------------------------------------------------------------
# Streaming OpenAI Client + Context Management Engine
# ---------------------------------------------------------------------------
class StrataCodeSession:
    def __init__(self, base_url: str, model_name: str, workspace: Path,
                 ctx_limit: int, runner: ToolRunner, reasoning_budget: int = 512,
                 max_steps: int = 20, show_thinking: bool = True):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.workspace = workspace
        self.ctx_limit = ctx_limit
        self.runner = runner
        self.reasoning_budget = reasoning_budget
        self.max_steps = max_steps
        self.show_thinking = show_thinking

        self.system_prompt, self.loaded_docs = build_system_prompt(workspace)
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.tool_stubs = {}  # msg_index -> compact stub for micro-compaction

        # Live telemetry
        self.last_prompt_tokens = 0
        self.last_cache_n = 0
        self.last_eval_n = 0
        self.last_tps = 0.0
        self.total_tool_calls = 0
        self.total_cache_hits = 0
        self.total_prompt_seen = 0
        self.compactions = 0

    def estimate_tokens(self) -> int:
        if self.last_prompt_tokens > 0:
            return self.last_prompt_tokens
        return sum(len(json.dumps(m)) for m in self.messages) // 4

    def _query_server_ctx(self):
        try:
            with urllib.request.urlopen(f"{self.base_url}/props", timeout=5) as r:
                props = json.loads(r.read())
            n_ctx = props.get("default_generation_settings", {}).get("n_ctx")
            if isinstance(n_ctx, int) and n_ctx > 0:
                self.ctx_limit = n_ctx
            alias = props.get("model_alias") or props.get("model_path")
            if alias and self.model_name == "local":
                self.model_name = Path(alias).name
        except Exception:
            pass

    def _stream_completion(self, messages: list, tools: list | None, max_tokens: int = 2048) -> tuple[dict, dict]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_budget_tokens": self.reasoning_budget,
        }
        if tools:
            payload["tools"] = tools

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        content_parts = []
        reasoning_parts = []
        tool_calls_map = {}  # index -> {id, type, function: {name, arguments}}
        timings = {}
        usage = {}

        in_thinking = False
        started_content = False

        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    ev = json.loads(data_s)
                except json.JSONDecodeError:
                    continue

                if "timings" in ev and ev["timings"]:
                    timings = ev["timings"]
                if "usage" in ev and ev["usage"]:
                    usage = ev["usage"]

                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                rc = delta.get("reasoning_content")
                if rc:
                    reasoning_parts.append(rc)
                    if self.show_thinking:
                        if not in_thinking:
                            sys.stdout.write(dim("\n[thinking] "))
                            in_thinking = True
                        sys.stdout.write(dim(rc))
                        sys.stdout.flush()

                cc = delta.get("content")
                if cc:
                    content_parts.append(cc)
                    if in_thinking:
                        sys.stdout.write("\n")
                        in_thinking = False
                    if not started_content:
                        started_content = True
                    sys.stdout.write(cc)
                    sys.stdout.flush()

                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls_map.setdefault(idx, {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

        if in_thinking or started_content:
            sys.stdout.write("\n")
            sys.stdout.flush()

        msg = {"role": "assistant", "content": "".join(content_parts)}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls_map:
            msg["tool_calls"] = [tool_calls_map[k] for k in sorted(tool_calls_map)]

        meta = {"timings": timings, "usage": usage}
        return msg, meta

    def _update_telemetry(self, meta: dict):
        t = meta.get("timings") or {}
        u = meta.get("usage") or {}
        cache_n = int(t.get("cache_n") or 0)
        prompt_n = int(t.get("prompt_n") or 0)
        pred_n = int(t.get("predicted_n") or 0)
        total_ctx = cache_n + prompt_n + pred_n
        if total_ctx == 0 and u:
            total_ctx = int(u.get("total_tokens") or 0)
        if total_ctx > 0:
            self.last_prompt_tokens = total_ctx
        self.last_cache_n = cache_n
        self.last_eval_n = prompt_n
        if cache_n + prompt_n > 0:
            self.total_cache_hits += cache_n
            self.total_prompt_seen += cache_n + prompt_n
        if t.get("predicted_per_second"):
            self.last_tps = float(t["predicted_per_second"])

    def print_status_bar(self):
        ctx = self.estimate_tokens()
        pct = 100.0 * ctx / max(1, self.ctx_limit)
        hit_pct = 100.0 * self.last_cache_n / max(1, self.last_cache_n + self.last_eval_n)
        bar_color = red if pct >= 80 else (yellow if pct >= 65 else dim)
        print(bar_color(
            f"[ctx: {ctx:,}/{self.ctx_limit:,} ({pct:.1f}%) | "
            f"cache: {hit_pct:.0f}% ({self.last_cache_n:,} tok) | "
            f"{self.last_tps:.1f} t/s | tools: {self.total_tool_calls}]"
        ))

    def micro_compact_observations(self, keep_recent_msgs: int = 8) -> int:
        """Stage 1: Replace old verbose tool results with compact 1-line stubs."""
        saved_chars = 0
        cutoff = max(1, len(self.messages) - keep_recent_msgs)
        for idx in range(1, cutoff):
            m = self.messages[idx]
            if m.get("role") == "tool" and idx in self.tool_stubs:
                cur = m.get("content", "")
                stub = self.tool_stubs[idx]
                if len(cur) > len(stub) + 400:
                    saved_chars += len(cur) - len(stub)
                    m["content"] = stub
        return saved_chars

    def compact_history(self, focus: str = ""):
        """Stage 2: LLM-generated structured context compaction (Claude Code /compact)."""
        if len(self.messages) <= 3:
            print(dim("[compact] History is already minimal."))
            return
        before_tok = self.estimate_tokens()
        print(cyan(f"\n[compact] Summarizing {len(self.messages) - 1} messages (~{before_tok:,} tokens)..."))

        # Preserve last complete user/assistant exchange if small, summarize everything prior
        transcript_lines = []
        for m in self.messages[1:]:
            role = m["role"].upper()
            txt = (m.get("content") or "").strip()
            if m.get("tool_calls"):
                calls = ", ".join(f"{tc['function']['name']}({tc['function']['arguments'][:120]})" for tc in m["tool_calls"])
                txt = (txt + "\n" if txt else "") + f"[tool_calls: {calls}]"
            if len(txt) > 1600:
                txt = txt[:1200] + "\n... [truncated] ...\n" + txt[-300:]
            transcript_lines.append(f"{role}: {txt}")

        focus_line = f"\nExtra focus requested by user: {focus}" if focus else ""
        comp_prompt = (
            "Compress the coding session below into a crisp, high-signal handoff summary so work can "
            "continue seamlessly with zero lost facts. Include sections:\n"
            "1. Goal\n2. Files Read & Key Facts (exact paths/symbols/line numbers)\n"
            "3. Edits Made & Verification Results\n4. Remaining Tasks / Open Issues"
            f"{focus_line}\n\n"
            "--- SESSION TRANSCRIPT ---\n" + "\n\n".join(transcript_lines)
        )

        old_think = self.show_thinking
        old_budget = self.reasoning_budget
        self.show_thinking = False
        self.reasoning_budget = 0
        try:
            summary_msg, meta = self._stream_completion(
                [
                    {"role": "system", "content": "You produce concise technical session handoff summaries."},
                    {"role": "user", "content": comp_prompt},
                ],
                tools=None,
                max_tokens=1024,
            )
            self._update_telemetry(meta)
        finally:
            self.show_thinking = old_think
            self.reasoning_budget = old_budget

        summary_text = (summary_msg.get("content") or "").strip()
        if not summary_text:
            print(red("[compact] Failed to generate summary; keeping existing history."))
            return

        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"[Compacted conversation state — continue seamlessly from here]\n\n{summary_text}",
            },
            {
                "role": "assistant",
                "content": "Understood. I have the compacted project state and am ready to continue.",
            },
        ]
        self.tool_stubs.clear()
        self.compactions += 1
        after_tok = sum(len(json.dumps(m)) for m in self.messages) // 4
        self.last_prompt_tokens = after_tok
        print(green(f"[compact] Context compacted: ~{before_tok:,} -> ~{after_tok:,} tokens (compaction #{self.compactions})."))

    def maybe_manage_context(self):
        ctx = self.estimate_tokens()
        ratio = ctx / max(1, self.ctx_limit)
        if ratio >= 0.80:
            print(yellow(f"\n[context] {pct_str(ratio)} of {self.ctx_limit:,} window reached — running auto-compaction..."))
            self.compact_history()
        elif ratio >= 0.65:
            saved = self.micro_compact_observations()
            if saved > 1000:
                print(dim(f"[context] Masked old tool outputs (-{saved:,} chars) to stay comfortably under {self.ctx_limit:,} ctx."))

    def run_turn(self, user_input: str):
        self.maybe_manage_context()
        self.messages.append({"role": "user", "content": user_input})

        for step in range(self.max_steps):
            try:
                msg, meta = self._stream_completion(self.messages, TOOLS_SCHEMA)
            except KeyboardInterrupt:
                print(yellow("\n[interrupted] Turn cancelled."))
                return
            except urllib.error.URLError as e:
                print(red(f"\n[error] Server request failed: {e}"))
                return

            self._update_telemetry(meta)
            self.messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                self.print_status_bar()
                return

            for tc in tool_calls:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {}
                arg_preview = ", ".join(f"{k}={repr(v)[:50]}" for k, v in parsed_args.items())
                print(cyan(f"\n[tool] {fn}({arg_preview})"))

                result_text, stub = self.runner.execute(fn, parsed_args)
                self.total_tool_calls += 1

                # Compact terminal preview of tool output
                first_lines = result_text.splitlines()[:4]
                preview = " | ".join(ln.strip()[:90] for ln in first_lines)
                print(dim(f"  -> {preview}"))

                msg_idx = len(self.messages)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_text,
                })
                self.tool_stubs[msg_idx] = stub

            # Check context pressure mid-loop too!
            self.maybe_manage_context()

        print(yellow(f"[limit] Reached --max-steps={self.max_steps} tool calls for this turn."))
        self.print_status_bar()


def pct_str(r: float) -> str:
    return f"{100.0 * r:.1f}%"


def read_host_mem() -> str:
    if IS_WINDOWS:
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                mib = 1024 * 1024
                avail = int(ms.ullAvailPhys // mib)
                phys_used = max(0, ms.ullTotalPhys - ms.ullAvailPhys)
                commit_used = max(0, ms.ullTotalPageFile - ms.ullAvailPageFile)
                swap_used = int(max(0, commit_used - phys_used) // mib)
                return f"MemAvail={avail} MiB | SwapUsed={swap_used} MiB"
        except Exception:
            pass
        return "unknown"
    if IS_MACOS:
        try:
            vm = subprocess.check_output(["vm_stat"], text=True, timeout=3)
            ps_m = re.search(r"page size of (\d+) bytes", vm)
            page_sz = int(ps_m.group(1)) if ps_m else 16384
            pages = {}
            for ln in vm.splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    num = v.strip().rstrip(".")
                    if num.isdigit():
                        pages[k.strip()] = int(num)
            avail_pages = (
                pages.get("Pages free", 0)
                + pages.get("Pages inactive", 0)
                + pages.get("Pages purgeable", 0)
            )
            avail = (avail_pages * page_sz) // (1024 * 1024)
            swap_used = 0
            try:
                sw_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=2)
                sw_m = re.search(r"used\s*=\s*([0-9.]+)([MGK])", sw_out)
                if sw_m:
                    val = float(sw_m.group(1))
                    unit = sw_m.group(2)
                    swap_used = int(val * 1024 if unit == "G" else (val / 1024 if unit == "K" else val))
            except Exception:
                pass
            return f"MemAvail={avail} MiB | SwapUsed={swap_used} MiB"
        except Exception:
            return "unknown"
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for ln in f:
                p = ln.split()
                if len(p) >= 2:
                    info[p[0].rstrip(":")] = int(p[1]) // 1024
        sw = max(0, info.get("SwapTotal", 0) - info.get("SwapFree", 0))
        return f"MemAvail={info.get('MemAvailable', 0)} MiB | SwapUsed={sw} MiB"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Auto-Server Lifecycle Helper
# ---------------------------------------------------------------------------
def server_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def find_default_model() -> Path | None:
    preferred_names = [
        "Qwen3.6-35B-A3B-Q4_K_M.spine.gguf",
        "Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf",
        "Qwen3-Coder-Next-Q4_K_M.spine.gguf",
        "Qwen4-35B-A3B-Q4_K_M.spine.gguf",
        "gemma-4-26B_q4_0-it.spine.gguf",
    ]
    search_dirs = [
        Path.cwd() / "models",
        Path(__file__).resolve().parent.parent / "models",
        Path.home() / "models",
    ]
    if not IS_WINDOWS:
        search_dirs.append(Path("/data/models"))

    seen = set()
    for d in search_dirs:
        try:
            rd = d.resolve()
        except Exception:
            rd = d
        if rd in seen or not rd.is_dir():
            continue
        seen.add(rd)
        for name in preferred_names:
            cand = rd / name
            if cand.is_file():
                return cand
        spines = sorted(p for p in rd.glob("*.spine.gguf") if p.is_file())
        if spines:
            return spines[0]
    return None


def launch_local_server(stratamoe_bin: Path, model: Path, port: int, ctx: int, preset: str, reserve: int,
                        ngl: str = "auto", kv_type: str = "q8_0"):
    log_path = Path(tempfile.gettempdir()) / "stratamoe_code_server.log"
    cmd = [
        sys.executable, str(stratamoe_bin), "serve", str(model),
        "--agent",
        "--preset", preset,
        "--ctx", str(ctx),
        "--reserve", str(reserve),
        "--kv-type", kv_type,
        "--ngl", str(ngl),
        "--port", str(port),
    ]
    print(cyan(f"[StrataCode] Starting local StrataMoE agent server ({model.name}, ctx={ctx})..."))
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    for i in range(90):
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(errors="replace")[-1200:]
            sys.exit(f"[StrataCode] Server exited early (code {proc.returncode}). Log:\n{tail}")
        if server_healthy(base_url):
            print(green(f"[StrataCode] Server ready at {base_url} ({i + 1}s) | {read_host_mem()}"))
            return proc, log_f
        time.sleep(1)
    proc.terminate()
    log_f.close()
    sys.exit(f"[StrataCode] Timed out waiting for server. Check {log_path}")


# ---------------------------------------------------------------------------
# Main REPL & Headless Runner
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        prog="stratamoe code",
        description="StrataCode — Local Claude-Code-style agentic coding harness for StrataMoE.",
    )
    p.add_argument("model", nargs="?", default=None, help="Path to .spine.gguf/.gguf (auto-detects Qwen3.6 if omitted)")
    p.add_argument("--workspace", "-w", default=".", help="Workspace directory (default: current directory)")
    p.add_argument("--url", default=None, help="Attach to an existing llama-server URL (default: http://127.0.0.1:8080)")
    p.add_argument("--port", type=int, default=8080, help="Local server port if auto-launching (default: 8080)")
    p.add_argument("--ctx", type=int, default=16384, help="Context window tokens (default: 16384 on 8 GB RAM)")
    p.add_argument("--preset", default="adaptive", choices=["adaptive", "bitaudit", "exact"])
    p.add_argument("--reserve", type=int, default=900, help="OS MemAvailable floor in MiB (default: 900)")
    p.add_argument("--kv-type", choices=["q8_0", "q4_0", "f16"], default="q8_0",
                   help="KV cache quantization type if auto-launching server (default: q8_0)")
    p.add_argument("-ngl", "--ngl", "--gpu-layers", dest="ngl", default="auto",
                   help="GPU offload layers for Spine+KV if auto-launching server (default: auto)")
    p.add_argument("--think", choices=["off", "low", "med", "high"], default="low",
                   help="Thinking token budget: off=0, low=512 (default), med=1536, high=unlimited")
    p.add_argument("--no-show-thinking", action="store_true", help="Hide thinking stream in terminal")
    p.add_argument("--max-steps", type=int, default=20, help="Max tool-call iterations per turn (default: 20)")
    p.add_argument("-y", "--yes", action="store_true", help="Auto-approve all file edits and shell commands (yolo mode)")
    p.add_argument("-p", "--prompt", default=None, help="Single headless prompt (like `claude -p`)")
    args = p.parse_args()

    think_map = {"off": 0, "low": 512, "med": 1536, "high": -1}
    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        sys.exit(f"[StrataCode] Workspace not found: {workspace}")

    base_url = args.url or f"http://127.0.0.1:{args.port}"
    srv_proc = None
    srv_log = None

    if server_healthy(base_url):
        print(green(f"[StrataCode] Attached to running server at {base_url}"))
    else:
        model_path = Path(args.model).resolve() if args.model else find_default_model()
        if not model_path or not model_path.exists():
            cli_hint = ".\\stratamoe.bat" if IS_WINDOWS else "./stratamoe"
            sys.exit(
                "[StrataCode] No running server found and no local model detected.\n"
                f"  Pull one first: {cli_hint} pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE"
            )
        stratamoe_bin = Path(__file__).resolve().parent.parent / "stratamoe"
        srv_proc, srv_log = launch_local_server(
            stratamoe_bin, model_path, args.port, args.ctx, args.preset, args.reserve,
            ngl=args.ngl, kv_type=args.kv_type,
        )

    def cleanup(*_):
        if srv_proc is not None and srv_proc.poll() is None:
            print(dim("\n[StrataCode] Stopping local StrataMoE server..."))
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
        if srv_log is not None:
            srv_log.close()

    try:
        signal.signal(signal.SIGTERM, lambda *_: (cleanup(), sys.exit(0)))
    except (AttributeError, ValueError, OSError):
        pass

    try:
        runner = ToolRunner(workspace, yolo=args.yes)
        session = StrataCodeSession(
            base_url=base_url,
            model_name="local",
            workspace=workspace,
            ctx_limit=args.ctx,
            runner=runner,
            reasoning_budget=think_map[args.think],
            max_steps=args.max_steps,
            show_thinking=not args.no_show_thinking,
        )
        session._query_server_ctx()

        if args.prompt:
            session.run_turn(args.prompt)
            return

        print(bold("\n=== StrataCode · Local Agentic Coding Harness ==="))
        print(dim(f"  Workspace : {workspace}"))
        print(dim(f"  Model     : {session.model_name} @ {base_url} (ctx={session.ctx_limit:,}, think={args.think})"))
        if session.loaded_docs:
            print(dim(f"  Memory    : {', '.join(session.loaded_docs)}"))
        print(dim("  Commands  : /status  /compact  /diff  /undo  /think [off|low|med|high]  /yolo  /clear  /save  /exit"))
        print(dim("  Drop-in   : ANTHROPIC_BASE_URL=" + base_url + " ANTHROPIC_AUTH_TOKEN=stratamoe claude\n"))

        while True:
            try:
                user_in = input(bold(blue("you> "))).strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                continue

            if not user_in:
                continue

            if user_in.startswith("/"):
                parts = user_in.split(maxsplit=1)
                cmd = parts[0].lower()
                rest = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit", "/q"):
                    break
                elif cmd == "/help":
                    print(
                        "  /status                 — show context usage, KV cache hit %, RAM/swap, modified files\n"
                        "  /compact [focus]        — summarize conversation to free context window\n"
                        "  /clear                  — reset conversation history\n"
                        "  /diff                   — show git diff --stat in workspace\n"
                        "  /undo                   — revert last file edit/write by agent\n"
                        "  /think off|low|med|high — adjust thinking token budget (0 / 512 / 1536 / unlimited)\n"
                        "  /yolo                   — toggle auto-approve for edits & bash\n"
                        "  /save <file.json>       — save session transcript\n"
                        "  /load <file.json>       — restore session transcript\n"
                        "  /exit                   — exit StrataCode"
                    )
                elif cmd == "/status":
                    ctx = session.estimate_tokens()
                    pct = 100.0 * ctx / max(1, session.ctx_limit)
                    cum_hit = 100.0 * session.total_cache_hits / max(1, session.total_prompt_seen)
                    print(cyan("=== StrataCode Status ==="))
                    print(f"  Context      : {ctx:,} / {session.ctx_limit:,} tokens ({pct:.1f}%) | compactions={session.compactions}")
                    print(f"  Prefix Cache : {cum_hit:.1f}% cumulative hit ({session.total_cache_hits:,} / {session.total_prompt_seen:,} prompt toks)")
                    print(f"  Speed        : {session.last_tps:.1f} t/s | tool calls={session.total_tool_calls} | think_budget={session.reasoning_budget}")
                    print(f"  Host RAM     : {read_host_mem()}")
                    print(f"  Edited Files : {', '.join(runner.modified_files) if runner.modified_files else '(none)'}")
                elif cmd == "/compact":
                    session.compact_history(focus=rest)
                elif cmd == "/clear":
                    session.messages = [{"role": "system", "content": session.system_prompt}]
                    session.tool_stubs.clear()
                    session.last_prompt_tokens = 0
                    print(green("Conversation cleared (system prompt & project memory retained)."))
                elif cmd == "/diff":
                    out = subprocess.run(["git", "diff", "--stat"], cwd=workspace, capture_output=True, text=True)
                    print(out.stdout.strip() or "(no git diff)")
                elif cmd == "/undo":
                    print(yellow(runner.undo_last()))
                elif cmd == "/think":
                    if rest in think_map:
                        session.reasoning_budget = think_map[rest]
                        print(green(f"Thinking budget set to {rest} ({session.reasoning_budget} tokens)."))
                    else:
                        print("Usage: /think off|low|med|high")
                elif cmd == "/yolo":
                    runner.yolo = not runner.yolo
                    print(yellow(f"Auto-approve (yolo) is now {'ON' if runner.yolo else 'OFF'}."))
                elif cmd == "/save":
                    out_p = Path(rest or "stratacode_session.json")
                    out_p.write_text(json.dumps(session.messages, indent=2), encoding="utf-8")
                    print(green(f"Saved {len(session.messages)} messages to {out_p}"))
                elif cmd == "/load":
                    in_p = Path(rest or "stratacode_session.json")
                    if not in_p.exists():
                        print(red(f"Not found: {in_p}"))
                    else:
                        session.messages = json.loads(in_p.read_text(encoding="utf-8"))
                        session.tool_stubs.clear()
                        print(green(f"Loaded {len(session.messages)} messages from {in_p}"))
                else:
                    print(red(f"Unknown command: {cmd} (try /help)"))
                continue

            session.run_turn(user_in)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
