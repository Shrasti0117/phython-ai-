import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    HIDDEN_DIM,
    LEARNING_RATE,
    MODEL_DIR,
    MODEL_PATH,
    NUM_LAYERS,
    PAD_TOKEN,
    TOKENIZER_PATH,
)
from dataset import (
    InterviewQuestionDataset,
    WordTokenizer,
    collate_batch,
    fetch_questions_from_mongodb,
    get_unique_subjects,
)
from inference import generate_question
from model import QuestionLSTM


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train():
    set_seed()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Fetching questions from MongoDB...")
    pairs = fetch_questions_from_mongodb()

    if not pairs:
        raise RuntimeError(
            "No training data found in MongoDB. Check database mcq_db, collection questions."
        )

    print(f"Loaded {len(pairs)} question records.")

    tokenizer = WordTokenizer()
    tokenizer.build_vocab(pairs)

    dataset = InterviewQuestionDataset(pairs, tokenizer)
    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty after tokenization. Check question text in MongoDB.")

    pad_idx = tokenizer.word2idx[PAD_TOKEN]
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, pad_idx),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QuestionLSTM(
        vocab_size=len(tokenizer.word2idx),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        pad_idx=pad_idx,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training on {device}...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
        for input_ids, target_ids in progress:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            optimizer.zero_grad()
            logits, _ = model(input_ids)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target_ids.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(len(dataloader), 1)
        print(f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": len(tokenizer.word2idx),
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
        },
        MODEL_PATH,
    )
    tokenizer.save(TOKENIZER_PATH)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved tokenizer to: {TOKENIZER_PATH}")

    print("\nSample generated questions:")
    subjects = get_unique_subjects(pairs)[:5]
    if len(subjects) < 5:
        subjects = subjects + [pairs[0][0]] * (5 - len(subjects))

    for index, subject in enumerate(subjects[:5], start=1):
        question = generate_question(model, tokenizer, subject, device)
        print(f"{index}. [{subject}] {question}")


if __name__ == "__main__":
    train()
