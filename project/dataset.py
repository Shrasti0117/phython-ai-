import json
import random
import re
from collections import Counter

import torch
from pymongo import MongoClient
from torch.utils.data import Dataset

from config import (
    COLLECTION_NAME,
    DB_NAME,
    EOS_TOKEN,
    MAX_SEQUENCE_LENGTH,
    MONGO_URI,
    PAD_TOKEN,
    SOS_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
)


def normalize_text(text):
    text = str(text).replace("_", " ").lower()
    return re.sub(r"[^a-z0-9+.#?\s]", " ", text)


def tokenize(text):
    return normalize_text(text).split()


class WordTokenizer:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}

    def build_vocab(self, pairs, min_freq=1):
        counter = Counter()
        for subject, question in pairs:
            counter.update(tokenize(subject))
            counter.update(tokenize(question))

        words = list(SPECIAL_TOKENS)
        words.extend(
            word for word, count in counter.items() if count >= min_freq and word not in SPECIAL_TOKENS
        )

        self.word2idx = {word: idx for idx, word in enumerate(words)}
        self.idx2word = {str(idx): word for word, idx in self.word2idx.items()}

    def encode(self, text):
        unk_idx = self.word2idx[UNK_TOKEN]
        return [self.word2idx.get(word, unk_idx) for word in tokenize(text)]

    def decode(self, token_ids):
        words = []
        for token_id in token_ids:
            word = self.idx2word.get(str(int(token_id)), UNK_TOKEN)
            if word in {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN}:
                continue
            words.append(word)
        return " ".join(words)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump({"word2idx": self.word2idx, "idx2word": self.idx2word}, file, indent=2)

    @classmethod
    def load(cls, path):
        tokenizer = cls()
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        tokenizer.word2idx = data["word2idx"]
        tokenizer.idx2word = data["idx2word"]
        return tokenizer


def fetch_questions_from_mongodb(subject_filter=None, difficulty_filter=None, limit=None, random_sample=False):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    query = {}
    if subject_filter:
        query["subject"] = {"$regex": re.escape(subject_filter), "$options": "i"}
    if difficulty_filter:
        query["difficulty"] = {"$regex": f"^{re.escape(difficulty_filter)}$", "$options": "i"}

    projection = {"_id": 0, "subject": 1, "question": 1, "difficulty": 1}

    if random_sample and limit:
        pipeline = [{"$match": query}, {"$sample": {"size": int(limit)}}, {"$project": projection}]
        docs = list(collection.aggregate(pipeline))
    else:
        cursor = collection.find(query, projection)
        if limit:
            cursor = cursor.limit(int(limit))
        docs = list(cursor)

    client.close()

    pairs = []
    for doc in docs:
        subject = doc.get("subject")
        question = doc.get("question")
        if subject and question:
            pairs.append((str(subject), str(question)))

    return pairs


class InterviewQuestionDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length=MAX_SEQUENCE_LENGTH):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_idx = tokenizer.word2idx[PAD_TOKEN]
        self.sos_idx = tokenizer.word2idx[SOS_TOKEN]
        self.eos_idx = tokenizer.word2idx[EOS_TOKEN]

        for subject, question in pairs:
            prompt_ids = tokenizer.encode(subject)
            question_ids = tokenizer.encode(question)
            full_sequence = prompt_ids + [self.sos_idx] + question_ids + [self.eos_idx]
            full_sequence = full_sequence[: self.max_length]

            if len(full_sequence) < 3:
                continue

            input_ids = full_sequence[:-1]
            target_ids = full_sequence[1:]
            self.samples.append((input_ids, target_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_batch(batch, pad_idx):
    max_len = max(len(input_ids) for input_ids, _ in batch)
    input_batch = []
    target_batch = []

    for input_ids, target_ids in batch:
        pad_count = max_len - len(input_ids)
        input_batch.append(input_ids + [pad_idx] * pad_count)
        target_batch.append(target_ids + [pad_idx] * pad_count)

    return torch.tensor(input_batch, dtype=torch.long), torch.tensor(target_batch, dtype=torch.long)


def get_unique_subjects(pairs):
    subjects = sorted({subject for subject, _ in pairs})
    random.shuffle(subjects)
    return subjects


def get_random_subject(topic=None):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    query = {}
    if topic:
        query["topic"] = {"$regex": f"^{re.escape(topic)}$", "$options": "i"}

    subjects = collection.distinct("subject", query) if query else collection.distinct("subject")
    client.close()
    if not subjects:
        return None
    return random.choice(subjects)


def get_random_topic(subject=None):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    query = {}
    if subject:
        query["subject"] = {"$regex": f"^{re.escape(subject)}$", "$options": "i"}

    topics = collection.distinct("topic", query)
    client.close()
    if not topics:
        return None
    return random.choice(topics)


def count_questions(subject=None, topic=None):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    query = {}
    if subject:
        query["subject"] = {"$regex": f"^{re.escape(subject)}$", "$options": "i"}
    if topic:
        query["topic"] = {"$regex": f"^{re.escape(topic)}$", "$options": "i"}
    count = collection.count_documents(query)
    client.close()
    return int(count)


def get_questions(subject=None, topic=None, difficulty=None, limit=1, exclude_ids=None):
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    query = {}
    if subject:
        query["subject"] = {"$regex": f"^{re.escape(subject)}$", "$options": "i"}
    if topic:
        query["topic"] = {"$regex": f"^{re.escape(topic)}$", "$options": "i"}
    if difficulty:
        query["difficulty"] = {"$regex": f"^{re.escape(difficulty)}$", "$options": "i"}
    if exclude_ids:
        query["_id"] = {"$nin": exclude_ids}

    pipeline = []
    if query:
        pipeline.append({"$match": query})
    pipeline.append({"$sample": {"size": min(int(limit), 50)}})

    docs = list(collection.aggregate(pipeline))
    client.close()
    return docs
