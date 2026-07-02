# Local AI Interview Question Generator

This project trains a local PyTorch LSTM model from MongoDB interview-question data.
It does not use OpenAI or any external LLM API.

## MongoDB Dataset

Expected source:

- Database: `mcq_db`
- Collection: `questions`

Document example:

```json
{
  "subject": "Computer_Networks_MCQ_Bank",
  "topic": "OSI Model",
  "question": "How many layers does OSI model have?",
  "options": ["5", "6", "7", "8"],
  "correctAnswer": "7",
  "difficulty": "medium"
}
```

Only `subject`, `question`, and optional `difficulty` are used for training.

## Setup

```bash
pip install -r requirements.txt
```

Optional environment variables:

```bash
set MONGO_URI=mongodb://localhost:27017/
set MONGO_DB_NAME=mcq_db
set MONGO_COLLECTION_NAME=questions
```

## Train

```bash
python train.py
```

The training script:

- Fetches data from MongoDB
- Builds a word-level tokenizer
- Trains an LSTM text generator
- Saves model weights and tokenizer in `saved_model/`
- Prints at least 5 generated sample questions

## Generate Questions

```bash
python inference.py
```

Example:

```text
Enter subject: DSA

Generated question:
"explain time complexity of binary search"
```
