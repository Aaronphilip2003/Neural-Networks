"""Chat with the trained network. Type quit to stop."""

import re

import torch

from data import BLANK, END, ME, THEM, UNK, format_turn, split_words, to_ids
from model import NextWordModel
from train import MODEL_FILE

MAX_WORDS = 50      # stop here if it never predicts <end>
TEMPERATURE = 0.7   # lower = safer and more repetitive, higher = more random


def load_model():
    """Rebuild the network from the saved file."""
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model found. Run train.py first.")
    saved = torch.load(MODEL_FILE, weights_only=True)
    model = NextWordModel(**saved["settings"])
    model.load_state_dict(saved["weights"])
    return model, saved["vocab"]


def generate(model, vocab, history):
    """Predict one word at a time until <end>. history is the chat so far, as words."""
    word_to_id = {word: i for i, word in enumerate(vocab)}
    context = model.settings["context"]
    never_say = [word_to_id[word] for word in (BLANK, UNK, THEM, ME)]

    ids = [word_to_id[BLANK]] * context + to_ids([*history, ME], word_to_id)
    reply = []

    with torch.no_grad():
        while len(reply) < MAX_WORDS:
            scores = model(torch.tensor([ids[-context:]]))[0]
            scores[never_say] = float("-inf")
            if not reply:
                scores[word_to_id[END]] = float("-inf")  # no empty replies

            probs = torch.softmax(scores / TEMPERATURE, dim=0)
            next_id = torch.multinomial(probs, 1).item()
            if vocab[next_id] == END:
                break

            ids.append(next_id)
            reply.append(vocab[next_id])

    return reply


def to_text(words):
    """Join words back into a sentence, with no space before punctuation."""
    return re.sub(r" ([.,!?;:])", r"\1", " ".join(words))


def main():
    model, vocab = load_model()
    history = []

    while True:
        try:
            message = input("them: ")
        except (EOFError, KeyboardInterrupt):
            break
        if message.strip().lower() == "quit":
            break

        history += format_turn(THEM, split_words(message))
        reply = generate(model, vocab, history)
        history += format_turn(ME, reply)
        print("son of aaron:", to_text(reply))


if __name__ == "__main__":
    main()
