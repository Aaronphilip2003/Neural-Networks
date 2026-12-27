"""Turn the cleaned chats into numbered training examples: 50 words in, next word out."""

import re
from collections import Counter
from pathlib import Path

import torch

PROCESSED = Path(__file__).resolve().parent.parent / "chats" / "processed"

CONTEXT = 50        # how many words the network sees
VOCAB_SIZE = 5000   # how many words it knows
TEST_SHARE = 0.1    # the most recent part of each chat, held back for testing

BLANK, UNK, THEM, ME, END = "<blank>", "<unk>", "<them>", "<me>", "<end>"
SPECIAL = [BLANK, UNK, THEM, ME, END]

LINK = re.compile(r"https?://\S+")
# words and numbers (including Hindi script), basic punctuation, single emojis
WORD = re.compile(r"[\w'\u0900-\u097f]+|[.,!?;:]|[\U0001f300-\U0001f3fa\U0001f400-\U0001faff\u2600-\u27bf]")


def split_words(text):
    """Split a message into lowercase words, punctuation marks and emojis."""
    text = LINK.sub(" ", text.lower().replace("\u2019", "'"))
    return WORD.findall(text)


def read_turns(path):
    """Read one chat as [speaker, words] turns, joining messages sent in a row."""
    turns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        role, _, message = line.partition(": ")
        speaker = ME if role == "Sender" else THEM
        words = split_words(message)
        if not words:
            continue
        if turns and turns[-1][0] == speaker:
            turns[-1][1].extend(words)
        else:
            turns.append([speaker, words])
    return turns


def format_turn(speaker, words):
    """<them> hey there   or   <me> hey <end>"""
    return [speaker, *words, END] if speaker == ME else [speaker, *words]


def build_vocab(turns):
    """List the most common words, with the special ones first."""
    counts = Counter(word for _, words in turns for word in words)
    common = counts.most_common(VOCAB_SIZE - len(SPECIAL))
    return SPECIAL + [word for word, _ in common]


def to_ids(words, word_to_id):
    """Swap each word for its number."""
    unknown = word_to_id[UNK]
    return [word_to_id.get(word, unknown) for word in words]


def make_examples(turns, word_to_id):
    """Slide along the chat, keeping only the examples where the next word is mine."""
    ids = [word_to_id[BLANK]] * CONTEXT
    X, Y = [], []
    for speaker, words in turns:
        for position, i in enumerate(to_ids(format_turn(speaker, words), word_to_id)):
            # position 0 is the <me> marker, which we always supply ourselves
            if speaker == ME and position > 0:
                X.append(ids[-CONTEXT:])
                Y.append(i)
            ids.append(i)
    return X, Y


def load_data():
    """Return the vocabulary, the training examples and the test examples."""
    chats = [read_turns(path) for path in sorted(PROCESSED.glob("*.txt"))]
    if not chats:
        raise SystemExit("No cleaned chats found. Run preprocess.py first.")

    train_chats, test_chats = [], []
    for turns in chats:
        split = int(len(turns) * (1 - TEST_SHARE))
        train_chats.append(turns[:split])
        test_chats.append(turns[split:])

    # Built from the training part only, so the test part stays unseen
    vocab = build_vocab([turn for turns in train_chats for turn in turns])
    word_to_id = {word: i for i, word in enumerate(vocab)}

    def examples(chats):
        X, Y = [], []
        for turns in chats:
            x, y = make_examples(turns, word_to_id)
            X += x
            Y += y
        return torch.tensor(X), torch.tensor(Y)

    return vocab, examples(train_chats), examples(test_chats)


if __name__ == "__main__":
    vocab, (X, Y), (X_test, Y_test) = load_data()
    print("vocabulary:", len(vocab))
    print("training examples:", X.shape, Y.shape)
    print("test examples:", X_test.shape, Y_test.shape)
