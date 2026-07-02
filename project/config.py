import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "mcq_db")
COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "questions")

MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "saved_model"))
MODEL_PATH = os.path.join(MODEL_DIR, "question_lstm.pt")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.json")

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "128"))
HIDDEN_DIM = int(os.getenv("HIDDEN_DIM", "256"))
NUM_LAYERS = int(os.getenv("NUM_LAYERS", "2"))
DROPOUT = float(os.getenv("DROPOUT", "0.2"))

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
EPOCHS = int(os.getenv("EPOCHS", "30"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "40"))
GENERATE_MAX_WORDS = int(os.getenv("GENERATE_MAX_WORDS", "24"))

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

