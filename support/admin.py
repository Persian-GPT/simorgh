"""Support desk for the Simorgh site.

  python admin.py pending                 -> unanswered messages as JSON
  python admin.py wait                    -> waits until a message arrives, then prints like pending
  python admin.py reply ID "answer text"  -> write the answer for ticket ID

Reads the web app URL and admin key from admin.json next to this file (never commit it).
"""
import json
import sys
import urllib.request
from pathlib import Path

CFG = json.loads((Path(__file__).with_name("admin.json")).read_text(encoding="utf-8"))


def call(**body):
    body["key"] = CFG["key"]
    req = urllib.request.Request(CFG["url"], data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "text/plain;charset=utf-8"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["pending"]:
        print(json.dumps(call(action="pending"), ensure_ascii=False, indent=1))
    elif sys.argv[1:2] == ["wait"]:
        # Blocks until there is at least one unanswered message, checking every 45 seconds, then prints them.
        import time
        while True:
            try:
                got = call(action="pending")
                if got.get("items"):
                    print(json.dumps(got, ensure_ascii=False, indent=1))
                    break
            except Exception as e:
                print(f"(check failed: {e!s:.80}; retrying)", file=sys.stderr, flush=True)
            time.sleep(45)
    elif sys.argv[1:2] == ["reply"] and len(sys.argv) == 4:
        print(json.dumps(call(action="reply", id=sys.argv[2], reply=sys.argv[3])))
    else:
        print(__doc__)
