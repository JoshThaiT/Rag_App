from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import ollama

load_dotenv()

'''OpenAI client and embedding configuration
client = OpenAI()
EMBED_MODEL = 'text-embedding-3-large'
EMBED_DIM = 3072
'''

#Use Ollama for embeddings
client = ollama.Client()
EMBED_MODEL = 'nomic-embed-text'
EMBED_DIM = 768

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, 'text', None)]
    chunks = []

    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks

''' Use OpenAI for embeddings
def embed_texts(texts: list[str] ) -> list[list[float]]:
    response = client.embeddings.create(
        input=texts, 
        model=EMBED_MODEL
    )
    return [item.embedding for item in response.data]
'''

def embed_texts_ollama(texts: list[str]) -> list[list[float]]:

    vectors: list[list[float]] = []
    for text in texts:
        response = client.embed(
            model=EMBED_MODEL,
            input=text,
            truncate=True,
            # Pin the context window. Without this, Ollama can launch the embed
            # runner with an oversized num_ctx and crash it (SIGTRAP), which
            # surfaces as a "connection refused" on the runner's /tokenize port.
            options={'num_ctx': 2048},
        )
        vectors.extend(response.embeddings)
    return vectors
