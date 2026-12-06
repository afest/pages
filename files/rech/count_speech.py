# -*- coding: utf-8 -*-
"""Посчитать свою речь по разговорам с нейросетью.

Что читает (определяет само):
  - выгрузку ChatGPT или Claude: архив .zip или conversations.json из него;
  - папку с файлами по дням, которую ведёт save_prompt.py (путь 2).

Что считает: слова-паразиты на 1000 слов по месяцам, первое слово фразы,
слова, которыми выделяется каждый месяц (по ним видны темы).
Только ваши сообщения, ответы нейросети не трогает.

Запуск:  python count_speech.py <файл или папка>
         python count_speech.py <файл или папка> --dump мои-сообщения.txt
         (--dump: ещё и сохранить ваши очищенные сообщения по месяцам — для разбора
          печатного текста: орфография, обороты, ясность, настроение)
Нужен только Python 3.9+, без библиотек.
"""
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

FILLERS = [
    "ну", "вот", "короче", "типа", "как бы", "в общем", "вообще", "на самом деле",
    "по факту", "по сути", "получается", "то есть", "в принципе", "слушай", "смотри",
    "кстати", "значит", "собственно", "реально", "просто", "это самое", "так сказать",
    "как говорится", "допустим", "если честно", "честно говоря", "блин", "прям", "тупо",
    "походу", "в целом", "как-то", "какой-то", "что-то",
]
STOP = set("""и в во не на что я с со а то как это по но к ко у же ты мы он она они оно бы ли да нет
так там тут вот ну из за от до для о об при про или либо если чтобы чтоб его ее их мне меня мной
мой моя мое мои нам нас наш наша наше наши тебе тебя твой твоя твое твои вы вам вас ваш все всего
всех всем еще уже только тоже также был была было были будет будут быть есть может можно надо
нужно нужна нужен где когда тогда потом сейчас здесь просто вообще очень этот эта эти этого этой
этих этому том тем тот та те той тех чем чего кто кого кому который которая которое которые
которых которой котором давай сделай сделать напиши написать посмотри смотри хочу хотел хотела
могу можешь пожалуйста спасибо какой какая какие какое такой такая такие такое тоже всё весь вся
свой своя свои своё себя себе сам сама само сами самый более менее больше меньше много мало
сначала дальше после перед через между потому поэтому почему зачем вроде типа короче значит
получается кстати реально прям ладно окей хорошо отлично ещё раз два три один одна одно""".split())

WORD_RE = re.compile(r"[а-яёa-z]+(?:-[а-яёa-z]+)?")
SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
NOISE_RE = re.compile(
    r"```.*?```|`[^`\n]*`|https?://\S+|www\.\S+|\S+@\S+\.\S+|[A-Za-z]:[\\/]\S*|~?/[\w.\-/]+/\S*"
    r"|\S+\.(?:md|py|js|ts|tsx|json|html|css|txt|pdf|png|jpg|csv|xlsx|docx)\b|<[^>]{1,200}>",
    re.S | re.I)
TAGGED_RE = re.compile(r"<([a-z][\w-]*)[^>]*>.*?</\1>", re.S | re.I)   # вставки в тегах
MD_LINE_RE = re.compile(r"^\s*(?:#{1,6} |[-*+] |\d+[.)] |\|)", re.M)
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BLOCK_RE = re.compile(r"^## (\d{2}:\d{2}:\d{2})\s*$", re.M)


def norm(text):
    return text.lower().replace("ё", "е")


def filler_pattern(phrase):
    p = re.escape(norm(phrase)).replace(r"\ ", r"\s+")
    return re.compile(r"(?<![а-яa-z-])" + p + r"(?![а-яa-z-])")


FILLER_P = {f: filler_pattern(f) for f in FILLERS}
FILLER_WORDS = {w for f in FILLERS for w in f.split()}


# ---------- чтение ----------

def ts_from(value):
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def from_claude(conv):
    for m in conv.get("chat_messages") or []:
        if m.get("sender") != "human":
            continue
        text = m.get("text") or "\n".join(
            c.get("text", "") for c in m.get("content") or [] if c.get("type") == "text")
        yield ts_from(m.get("created_at")), text, None


def from_chatgpt(conv):
    mapping = conv.get("mapping") or {}
    ids, node = [], conv.get("current_node")
    while node and node in mapping:          # основная ветка, без отменённых правок
        ids.append(node)
        node = mapping[node].get("parent")
    if not ids:
        ids = list(mapping)
    for nid in reversed(ids):
        msg = (mapping.get(nid) or {}).get("message") or {}
        if (msg.get("author") or {}).get("role") != "user":
            continue
        if (msg.get("metadata") or {}).get("is_visually_hidden_from_conversation"):
            continue
        content = msg.get("content") or {}
        if content.get("content_type") not in ("text", "multimodal_text"):
            continue                          # инструкции профиля и служебное — не речь
        parts, voice = [], None
        for p in content.get("parts") or []:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("content_type") == "audio_transcription":
                parts.append(p.get("text", ""))
                voice = True                  # голосовой режим ChatGPT
        when = ts_from(msg.get("create_time")) or ts_from(conv.get("create_time"))
        yield when, "\n".join(parts), voice


def from_json_bytes(raw):
    data = json.loads(raw.decode("utf-8"))
    if isinstance(data, dict):
        data = data.get("conversations") or [data]
    for conv in data:
        if not isinstance(conv, dict):
            continue
        if "chat_messages" in conv:
            yield from from_claude(conv)
        elif "mapping" in conv:
            yield from from_chatgpt(conv)


def from_folder(root):
    for day in sorted(p for p in root.rglob("*") if p.is_dir() and DAY_RE.match(p.name)):
        for md in sorted(day.glob("*.md")):
            text = md.read_text(encoding="utf-8", errors="replace")
            ms = list(BLOCK_RE.finditer(text))
            for i, m in enumerate(ms):
                end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
                when = datetime.strptime(day.name + " " + m.group(1), "%Y-%m-%d %H:%M:%S")
                yield when, text[m.end():end].strip(), None


def load(path):
    path = Path(path)
    if path.is_dir():
        return list(from_folder(path))
    if zipfile.is_zipfile(path):
        out = []
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if re.search(r"(^|/)conversations[^/]*\.json$", name):
                    out += list(from_json_bytes(z.read(name)))
        return out
    return list(from_json_bytes(path.read_bytes()))


# ---------- очистка: оставить только речь ----------

def looks_pasted(text):
    if text.count("```") >= 2 or len(MD_LINE_RE.findall(text)) >= 3:
        return True
    if len(text) >= 1500:
        words = max(1, len(text.split()))
        fill = sum(len(p.findall(norm(text))) for p in FILLER_P.values())
        return fill / words < 0.005           # длинно и без единого паразита — чужой текст
    return False


def clean(items):
    rows = []
    for when, text, voice in items:
        text = (text or "").strip()
        if not text or when is None or looks_pasted(text):
            continue
        body = re.sub(r"\s+", " ", NOISE_RE.sub(" ", TAGGED_RE.sub(" ", text))).strip()
        if len(WORD_RE.findall(norm(body))) < 3:
            continue
        if voice is None:
            voice = text.rstrip().endswith(".")   # диктовка ставит точку, в печати её обычно нет
        rows.append({"month": when.strftime("%Y-%m"), "date": when.strftime("%Y-%m-%d"),
                     "text": norm(body), "raw": body, "voice": voice})
    heads = Counter(r["text"][:70] for r in rows if len(r["text"]) > 40)
    repeated = {h for h, c in heads.items() if c >= 3}    # шаблонные сообщения
    return [r for r in rows if r["text"][:70] not in repeated], len(items)


# ---------- подсчёт ----------

def words_of(rows):
    return sum(len(WORD_RE.findall(r["text"])) for r in rows)


def per_1000(rows):
    full = "\n".join(r["text"] for r in rows)
    w = max(1, words_of(rows))
    return {f: len(p.findall(full)) * 1000 / w for f, p in FILLER_P.items()}


def openers(rows):
    c = Counter()
    for r in rows:
        for s in SENT_RE.split(r["text"]):
            t = WORD_RE.findall(s)
            if len(t) >= 3:
                c[t[0]] += 1
    return c


def stem(w):
    return w[:6]


def month_topics(by_month, top=12):
    forms, counts = defaultdict(Counter), {}
    for mo, rows in by_month.items():
        c = Counter()
        for r in rows:
            for w in WORD_RE.findall(r["text"]):
                if len(w) > 3 and w not in STOP and w not in FILLER_WORDS:
                    c[stem(w)] += 1
                    forms[stem(w)][w] += 1
        counts[mo] = c
    total = Counter()
    for c in counts.values():
        total.update(c)
    n_all = sum(total.values())
    out = {}
    for mo, c in counts.items():
        n = sum(c.values())
        if n < 300 or n_all - n < 300:
            continue
        min_count = max(3, n // 500)
        rows = []
        for s, a in c.items():
            if a < min_count:
                continue
            ratio = (a / n) / ((total[s] - a + 1) / (n_all - n))
            rows.append((forms[s].most_common(1)[0][0], a, ratio))
        out[mo] = sorted(rows, key=lambda r: -r[2] * min(r[1], 40))[:top]
    return out


def table(header, lines):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *lines)]
    fmt = "  ".join("{:<%d}" % w for w in widths)
    return "\n".join([fmt.format(*header)] + [fmt.format(*map(str, ln)) for ln in lines])


def report(rows, total_msgs):
    months = sorted({r["month"] for r in rows})
    by_month = {m: [r for r in rows if r["month"] == m] for m in months}
    voice = [r for r in rows if r["voice"]]
    share = 100 * len(voice) / max(1, len(rows))
    split_ok = 10 <= share <= 90 and words_of(voice) >= 2000
    out = ["# Сводка",
           f"Ваших сообщений: {total_msgs}. Осталось после очистки: {len(rows)} "
           f"(убраны вставленные тексты, код, ссылки, пути, шаблоны).",
           f"Слов: {words_of(rows)}. Месяцев: {len(months)}.",
           f"С точкой в конце (похоже на голос): {share:.0f}%."]
    if not split_ok:
        out.append("Разделить голос и текст по точке не выходит: точка стоит почти везде или "
                   "почти нигде, либо голоса мало. Дальше всё считается вместе.")
    if share < 10:
        out.append("Похоже, вы в основном печатаете. В печатном тексте паразитов мало: их отсекаешь, "
                   "пока пишешь. Цифры ниже смотрите как срез, а печатную речь лучше разобрать "
                   "по смыслу: запустите с --dump и отдайте файл чату.")
    out.append("")
    out.append(table(["месяц", "сообщений", "слов", "голос, %", "в сравнении"],
                     [[m, len(by_month[m]), words_of(by_month[m]),
                       round(100 * sum(r["voice"] for r in by_month[m]) / len(by_month[m])),
                       "да" if words_of(by_month[m]) >= 1000 else "нет, мало слов"]
                      for m in months]))

    groups = [("все сообщения", rows)]
    if split_ok:
        groups.append(("только голос", voice))
    for title, grp in groups:
        gm = {m: [r for r in grp if r["month"] == m] for m in months}
        good = [m for m in months if words_of(gm[m]) >= 1000]
        overall = per_1000(grp)
        top = [f for f, v in sorted(overall.items(), key=lambda kv: -kv[1]) if v > 0][:12]
        out += ["", f"# Слова-паразиты на 1000 слов — {title}",
                "Месяцы, где меньше 1000 слов, не показаны: там цифры прыгают от пары сообщений."]
        if not good:
            out.append("Мало слов для помесячного счёта.")
            continue
        rates = {m: per_1000(gm[m]) for m in good}
        out.append(table(["слово", "всего"] + good,
                         [[f, f"{overall[f]:.1f}"] + [f"{rates[m][f]:.1f}" for m in good]
                          for f in top]))
        solid = [m for m in good if words_of(gm[m]) >= 3000]
        if len(solid) < 2:
            out += ["", "Сравнить первый и последний месяц нельзя: нужно хотя бы два месяца "
                        "от 3000 слов. Таблица выше — срез, а не динамика."]
        else:
            a, b = solid[0], solid[-1]
            ch = []
            for f in FILLERS:
                x, y = rates[a][f], rates[b][f]
                if max(x, y) >= 0.5:
                    ch.append((f, x, y, (y + 0.1) / (x + 0.1)))
            ch.sort(key=lambda r: -r[3])
            up = [r for r in ch[:5] if r[3] > 1.3]
            down = [r for r in ch[::-1][:5] if r[3] < 0.77]
            out += ["", f"Выросло сильнее всего ({a} → {b}, слов {words_of(gm[a])} → {words_of(gm[b])}):"]
            out += [f"  {f}: {x:.1f} → {y:.1f}" for f, x, y, k in up] or ["  ничего заметно"]
            out += [f"Упало сильнее всего ({a} → {b}):"]
            out += [f"  {f}: {x:.1f} → {y:.1f}" for f, x, y, k in down] or ["  ничего заметно"]
            pairs = [(d[0], u[0]) for d in down for u in up
                     if d[3] <= 0.5 and u[3] >= 2 and d[1] >= 1 and u[2] >= 1]
            for old, new in pairs[:2]:
                out.append(f"Возможная смена: «{old}» упало минимум вдвое, «{new}» за то же время "
                           f"выросло минимум вдвое. Похоже, одна привычка сменила слово.")

    op = openers(rows)
    n_sent = sum(op.values())
    out += ["", "# Первое слово фразы",
            f"Фраз от трёх слов: {n_sent}. Доля фраз, которые начинаются с этого слова:"]
    good = [m for m in months if words_of(by_month[m]) >= 1000]
    mop = {m: openers(by_month[m]) for m in good}
    lines = []
    for w, c in op.most_common(10):
        line = [w, f"{100 * c / max(1, n_sent):.1f}%"]
        line += [f"{100 * mop[m][w] / max(1, sum(mop[m].values())):.1f}%" for m in good]
        lines.append(line)
    out.append(table(["слово", "всего"] + good, lines))

    out += ["", "# Чем выделяется каждый месяц",
            "Слова, которые в этом месяце встречаются заметно чаще, чем в остальные. По ним видны темы."]
    topics = month_topics(by_month)
    if not topics:
        out.append("Мало данных: нужно хотя бы два месяца, в которых больше пары сотен слов.")
    for m, ws in topics.items():
        out.append(f"{m}: " + ", ".join(w for w, a, k in ws))
    return "\n".join(out)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    items = load(sys.argv[1])
    rows, total = clean(items)
    if not rows:
        print("Не нашёл ваших сообщений. Проверьте, что это выгрузка ChatGPT или Claude "
              "(conversations.json или архив) либо папка с файлами по дням.")
        return 1
    print(report(rows, total))
    if "--dump" in sys.argv:
        i = sys.argv.index("--dump")
        path = Path(sys.argv[i + 1] if len(sys.argv) > i + 1 else "мои-сообщения.txt")
        dump(rows, path)
        print(f"\nСообщения сохранены: {path} ({len(rows)} шт.)")
    return 0


def dump(rows, path):
    """Очищенные сообщения по месяцам, как написаны: регистр и знаки не тронуты."""
    voice = [r for r in rows if r["voice"]]
    share = 100 * len(voice) / max(1, len(rows))
    mark = 10 <= share <= 90 and words_of(voice) >= 2000   # пометку «голос» ставим, только если признак работает
    lines = []
    for m in sorted({r["month"] for r in rows}):
        part = sorted((r for r in rows if r["month"] == m), key=lambda r: r["date"])
        lines += [f"# {m} · сообщений: {len(part)}", ""]
        lines += [f"[{r['date']}{' · голос' if mark and r['voice'] else ''}] {r['raw']}" for r in part]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
