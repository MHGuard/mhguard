"""MH-Guard-v3: role-conditioned, label-free graph anomaly detector.

No external LLM API calls are made anywhere in this package. All embeddings
(x) are assumed to be precomputed frozen SentenceBERT vectors passed in as
plain tensors -- this package never instantiates or downloads any embedding
model.
"""
