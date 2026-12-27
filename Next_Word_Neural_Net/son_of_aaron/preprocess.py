"""Turn WhatsApp exports into plain "Sender: ..." / "Replier: ..." lines.

Reads every .txt file in chats/ and writes the cleaned copy to chats/processed/.
That folder is inside chats/, so git ignores it too.
"""

import re
from pathlib import Path

ME = "Aaron"  # your name exactly as it appears in the exports

CHATS = Path(__file__).resolve().parent.parent / "chats"
PROCESSED = CHATS / "processed"

# WhatsApp puts this invisible character in front of text it wrote itself
MARK = "\u200e"

# [date, time] name: message
MESSAGE_START = re.compile(r"^\u200e?\[\d+/\d+/\d+, [^\]]+\] ([^:]+):(?: (.*))?$")
EDITED = re.compile(r"\u200e<This message was edited>")
MEDIA = re.compile(r"\u200e(?:image|video|audio|sticker|GIF|video note|Contact card) omitted")
MENTION = re.compile(r"@\u2068[^\u2069]*\u2069")
INVISIBLE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def read_messages(text):
    """Split an export into [name, message] pairs, including multi-line messages."""
    messages = []
    for line in text.replace("\r\n", "\n").split("\n"):
        start = MESSAGE_START.match(line)
        if start:
            messages.append([start[1], start[2] or ""])
        elif messages:
            messages[-1][1] += "\n" + line
    return messages


def clean(message):
    """Return the text a person typed, or "" if there wasn't any."""
    message = EDITED.sub("", message)
    message = MEDIA.sub("", message).strip()

    # Calls, deleted messages and other notices written by WhatsApp
    if message.startswith(MARK) or "document omitted" in message:
        return ""

    message = MENTION.sub("", message)
    message = INVISIBLE.sub("", message)
    return " ".join(message.split())


def main():
    PROCESSED.mkdir(exist_ok=True)

    for path in sorted(CHATS.glob("*.txt")):
        messages = read_messages(path.read_text(encoding="utf-8"))

        if ME not in {name for name, _ in messages}:
            print(f"{path.name}: skipped, no messages from {ME}")
            continue

        lines = []
        for name, message in messages:
            message = clean(message)
            if message:
                role = "Sender" if name == ME else "Replier"
                lines.append(f"{role}: {message}")

        (PROCESSED / path.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{path.name}: kept {len(lines)} of {len(messages)} messages")


if __name__ == "__main__":
    main()
