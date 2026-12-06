# -*- coding: utf-8 -*-
"""Сохранять каждое ваше сообщение в Claude Code в папку дня.

Как хук: Claude Code передаёт сообщение сюда перед отправкой, скрипт дописывает его в
    ~/speech/ГГГГ-ММ-ДД/<сессия>.md
Папку можно сменить переменной окружения SPEECH_DIR.

Разово подтянуть то, что Claude Code уже хранит у себя (обычно последние 30 дней):
    python save_prompt.py --backfill

Посчитать: python count_speech.py ~/speech
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("SPEECH_DIR") or Path.home() / "speech")
PROJECTS = Path(os.environ.get("CLAUDE_PROJECTS") or Path.home() / ".claude" / "projects")


def is_speech(text):
    # служебные вставки начинаются с «<», команды — с «/»
    return bool(text) and not text.startswith(("<", "/"))


def append(when, session, text, suffix=""):
    day = ROOT / when.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    with open(day / f"{session[:8]}{suffix}.md", "a", encoding="utf-8") as f:
        f.write(f"## {when:%H:%M:%S}\n{text}\n\n")


def hook():
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace"))
        text = (data.get("prompt") or "").strip()
        if is_speech(text):
            append(datetime.now(), data.get("session_id") or "session", text)
    except Exception:
        pass                                   # хук не должен мешать работе
    return 0


def user_text(entry):
    if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isSidechain"):
        return ""
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list) or any(
            isinstance(c, dict) and c.get("type") == "tool_result" for c in content):
        return ""                              # ответы инструментов — не ваши слова
    parts = [c.get("text", "").strip() for c in content
             if isinstance(c, dict) and c.get("type") == "text"]
    return "\n".join(p for p in parts if is_speech(p))


def backfill():
    done = 0
    for log in sorted(PROJECTS.rglob("*.jsonl")):
        if "subagent" in str(log):             # сообщения помощников пишет нейросеть, не вы
            continue
        for line in open(log, encoding="utf-8", errors="replace"):
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            text = user_text(entry)
            stamp = entry.get("timestamp")
            if not is_speech(text) or not stamp:
                continue
            when = datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone()
            session = entry.get("sessionId") or log.stem
            day = ROOT / when.strftime("%Y-%m-%d")
            if (day / f"{session[:8]}.md").exists():
                continue                       # этот день сессии уже записал хук
            append(when, session, text, "-import")
            done += 1
    print(f"Перенесено сообщений: {done}. Папка: {ROOT}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if "--backfill" in sys.argv:
        if any(ROOT.glob("*/*-import.md")):
            print(f"В {ROOT} уже есть перенесённое. Удалите файлы *-import.md, чтобы перенести заново.")
            sys.exit(1)
        sys.exit(backfill())
    sys.exit(hook())
