# خوندن گفتگوهای واقعی از data/chat_raw. هر گفتگو می‌شه فهرستی از حرف‌ها، یکی در میون: کاربر، مدل، کاربر، ...
# TalkFa: https://github.com/neda-jamshidi/TalkFa
# mauxitalk-persian: https://huggingface.co/datasets/xmanii/mauxitalk-persian
# Aya: https://huggingface.co/datasets/CohereLabs/aya_dataset
# SynTran-fa: https://huggingface.co/datasets/SLPL/syntran-fa
# Persian Chat: https://huggingface.co/datasets/saied/Persian_Chat_Dataset
import csv
import io
import json
import random
import re
import zipfile

import pyarrow.parquet as pq

import config
from prepare import normalize


def clean(text):
    return re.sub(r"\s+", " ", normalize(text)).strip()  # هر حرف توی یه خط


def merge(turns):
    """اگه یه نفر دو بار پشت سر هم حرف زده، حرف‌هاش رو یکی می‌کنه."""
    result = []
    for speaker, text in turns:
        if result and result[-1][0] == speaker:
            result[-1][1] += " " + text
        else:
            result.append([speaker, text])
    return result


def mentions(name, text):
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)


def read_csv(archive, name):
    path = next(n for n in archive.namelist() if n.endswith(name))
    with archive.open(path) as file:
        yield from csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig", newline=""))


def read_daily(archive):
    """گفتگوهای روزمره. اونایی که اسم طرف رو صدا می‌زنن کنار می‌رن، وگرنه مدل به تو هم می‌گه «رضا»."""
    dialogs = {}
    for row in read_csv(archive, "dailydialog_fa.csv"):
        dialogs.setdefault(row["original_index"], []).append((row["speaker"].strip(), clean(row["text"])))
    for turns in dialogs.values():
        names = {speaker for speaker, _ in turns}
        if len(names) == 2 and not any(mentions(n, text) for n in names for _, text in turns):
            yield [text for _, text in merge(turns)]


def read_wiki(archive):
    """گپ درباره‌ی مقاله‌های ویکی‌پدیا. چند تایی JSON خراب دارن و کنار می‌رن."""
    for row in read_csv(archive, "wiki_fadial.csv"):
        try:
            turns = [(t["speaker"], clean(t["text"])) for t in json.loads(row["dialogue"])["dialogue"]]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        yield [text for _, text in merge(turns)]


def read_mauxitalk(path):
    for messages in pq.read_table(path, columns=["messages"]).column(0).to_pylist():
        turns = merge([(m["role"], clean(m["content"])) for m in messages if m["role"] != "system"])
        if turns and turns[0][0] == "user":
            yield [text for _, text in turns]


def cut(text, limit=700):
    """جواب‌های خیلی بلند رو سر آخرین جمله‌ی کامل می‌بره تا توی ۵۱۲ توکن جا بشن."""
    if len(text) <= limit:
        return text
    text = text[:limit]
    end = max(text.rfind(c) for c in ".!؟")
    return text[:end + 1] if end > limit // 3 else None


def read_aya(path):
    """Aya (Apache 2.0): سؤال و جواب‌هایی که خود آدم‌ها نوشتن؛ فقط بخش فارسی."""
    rows = pq.read_table(path, columns=["inputs", "targets", "language_code"]).to_pylist()
    for row in rows:
        if row["language_code"] == "pes" and "http" not in row["targets"]:
            yield [clean(row["inputs"]), cut(clean(row["targets"]))]


def read_syntran(path, keep=8_000):
    """SynTran-fa (MIT): سؤال کوتاه + جواب کامل. جواب‌هایی که جواب کوتاه رو دو بار تکرار کردن خرابن.
    فقط بخشی ازش میاد تا مدل همه‌ی جواب‌هاش رو یه‌خطی و دانشنامه‌ای نده."""
    rows = pq.read_table(path, columns=["question", "short_answer", "fluent_answer"]).to_pylist()
    good = [r for r in rows if r["fluent_answer"].count(r["short_answer"].strip()) == 1]
    rng = random.Random(config.SEED)
    for row in rng.sample(good, min(keep, len(good))):
        yield [clean(row["question"]), clean(row["fluent_answer"])]


def read_persian_chat(path):
    """Persian Chat (MIT): گفتگوهای چندمرحله‌ای ترجمه‌شده از UltraChat."""
    for messages in pq.read_table(path, columns=["messages"]).column(0).to_pylist():
        turns = merge([(m["role"], clean(m["content"])) for m in messages])
        if not turns or turns[0][0] != "user":
            continue
        dialog = []
        for i, (_, text) in enumerate(turns[:4]):  # دو دور اول گفتگو کافیه
            text = cut(text) if i % 2 else text
            if not text:
                break
            dialog.append(text)
        yield dialog[:len(dialog) // 2 * 2]


# پوشه‌ی هر دیتاست توی data/chat_raw و خواننده‌اش
PARQUET_READERS = {"mauxitalk": read_mauxitalk, "aya": read_aya,
                   "syntran": read_syntran, "persian_chat": read_persian_chat}


def read_dialogs(verbose=False):
    """خروجی: فهرست (گفتگو، دوطرفه؟). دوطرفه یعنی هر دو نفر آدمن و مدل می‌تونه جای هر کدوم باشه."""
    csv.field_size_limit(10**8)
    found = []
    talkfa = sorted(config.CHAT_RAW_DIR.rglob("*.zip")) if config.USE_TALKFA else []
    for path in talkfa:
        with zipfile.ZipFile(path) as archive:
            found += [(d, True) for d in read_daily(archive)]
            found += [(d, True) for d in read_wiki(archive)]
    for name, reader in PARQUET_READERS.items():
        for path in sorted((config.CHAT_RAW_DIR / name).glob("*.parquet")):
            got = [(d, False) for d in reader(path)]
            if verbose:
                print(f"{name}: {len(got)}", flush=True)
            found += got
    return [(d, both) for d, both in found if len(d) >= 2 and all(d)]


def views(dialog, both):
    """گفتگوی دوطرفه دو تا نمونه می‌ده: یه بار مدل نفر دومه، یه بار نفر اول."""
    return [dialog, dialog[1:]] if both and len(dialog) >= 3 else [dialog]
