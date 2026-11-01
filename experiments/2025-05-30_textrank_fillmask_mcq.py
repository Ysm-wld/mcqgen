
import os
import re
import docx2txt
import PyPDF2
import nltk
import spacy
import torch
import logging
from nltk.corpus import stopwords
from rake_nltk import Rake
from transformers import T5Tokenizer, T5ForConditionalGeneration, pipeline
from summa import summarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Setup logging
logging.basicConfig(level=logging.INFO)
nltk.download("stopwords")
nltk.download("punkt")

nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words("english"))
fill_mask = pipeline("fill-mask", model="bert-base-uncased")

# ------------------------- Text Extraction -------------------------
def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".pdf":
            text = ""
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
            return text
        elif ext == ".docx":
            return docx2txt.process(file_path)
        elif ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
    except Exception as e:
        logging.error("Error reading file: %s", e)
        return ""

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?i)page \d+ of \d+", "", text)
    text = re.sub(r"\[image.*?\]", "", text)
    return text.strip()

# ------------------------- Key Sentence Extraction -------------------------
def extract_important_sentences(text, ratio=0.3):
    try:
        return summarizer.summarize(text, split=True, ratio=ratio)
    except Exception:
        return []

# ------------------------- Candidate Answer Extraction -------------------------
def extract_candidate_answers(sentence):
    doc = nlp(sentence)
    noun_chunks = [chunk.text for chunk in doc.noun_chunks if len(chunk.text.split()) <= 4]
    entities = [ent.text for ent in doc.ents if len(ent.text.split()) <= 4]
    return list(set(noun_chunks + entities))

# ------------------------- Distractor Generation -------------------------
def get_distractors(answer, sentence):
    masked_sentence = sentence.replace(answer, "[MASK]", 1)
    predictions = fill_mask(masked_sentence)
    distractors = []
    for p in predictions:
        token = p['token_str']
        if token.lower() != answer.lower() and token.lower() not in distractors and token.isalpha():
            distractors.append(token)
        if len(distractors) == 3:
            break
    return distractors

# ------------------------- MCQ Creation and Filtering -------------------------
def is_good_mcq(mcq):
    if not mcq or "_____" not in mcq["question"] or len(mcq["question"].split()) < 6:
        return False
    if any(o.strip() in [".", ",", "-", ":", ";"] for o in mcq["options"]):
        return False
    if len(set(o.lower() for o in mcq["options"])) < len(mcq["options"]):
        return False
    return True

def create_mcq(sentence):
    candidates = extract_candidate_answers(sentence)
    for answer in candidates:
        if re.search(re.escape(answer), sentence, re.IGNORECASE):
            distractors = get_distractors(answer, sentence)
            if not distractors or len(distractors) < 2:
                continue
            pattern = re.compile(re.escape(answer), re.IGNORECASE)
            question = pattern.sub("_____", sentence, count=1)
            mcq = {
                "question": question.strip(),
                "options": [answer] + distractors,
                "answer": answer.strip()
            }
            if is_good_mcq(mcq):
                return mcq
    return None

# ------------------------- Full Pipeline -------------------------
def load_models():
    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    model = T5ForConditionalGeneration.from_pretrained("t5-base")
    return model, tokenizer

def process_document_for_mcqs(file_path):
    raw_text = clean_text(extract_text_from_file(file_path))
    key_sentences = extract_important_sentences(raw_text, ratio=0.3)
    unique_questions = set()
    mcqs = []

    for sent in key_sentences:
        mcq = create_mcq(sent)
        if mcq and mcq["question"] not in unique_questions:
            unique_questions.add(mcq["question"])
            mcqs.append(mcq)

    return mcqs

# ------------------------- Run Example -------------------------
if __name__ == "__main__":
    file_path = "ex1.pdf"

    print("Loading models...")
    model, tokenizer = load_models()

    print("Processing document...")
    mcqs = process_document_for_mcqs(file_path)

    print("\nGenerated High-Quality MCQs:\n")
    for idx, q in enumerate(mcqs):
        print(f"Q{idx+1}: {q['question']}")
        for i, opt in enumerate(q['options']):
            print(f"   {chr(65+i)}. {opt}")
        print(f"Answer: {q['answer']}")
        print("-" * 50)
