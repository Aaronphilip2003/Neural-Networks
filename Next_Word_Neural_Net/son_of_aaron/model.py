"""The network: 50 words -> embedding -> hidden layer -> one score per word."""

import torch
from torch import nn


class NextWordModel(nn.Module):
    def __init__(self, vocab_size, context, embedding_size=32, hidden_size=128):
        super().__init__()
        # Saved with the weights, so the same network can be rebuilt later
        self.settings = {
            "vocab_size": vocab_size,
            "context": context,
            "embedding_size": embedding_size,
            "hidden_size": hidden_size,
        }
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.hidden = nn.Linear(context * embedding_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, inputs):
        e = self.embedding(inputs)               # [batch, 50, 32]
        flat = e.flatten(start_dim=1)            # [batch, 1600]
        a1 = torch.relu(self.hidden(flat))       # [batch, 128]
        return self.output(a1)                   # [batch, vocab_size]
