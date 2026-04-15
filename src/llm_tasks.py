"""
llm_tasks.py  –  LLM-based tasks for Phase 2 (steps 16 & 17).

Uses Hugging Face transformers hosted locally (no API key required).

Step 16: Summarise 10 reviews > 100 words into ~50 words.
          Model: facebook/bart-large-cnn

Step 17: Generate a service-representative response to a question-type review.
          Model: google/flan-t5-base

Compatible with transformers >= 4.x and 5.x (avoids pipeline() task name changes).
"""

# ---------------------------------------------------------------------------
# Lazy model loading — loads models directly, bypasses pipeline() task names
# ---------------------------------------------------------------------------

_summariser   = None
_t5_model     = None
_t5_tokenizer = None


def _get_summariser():
    global _summariser
    if _summariser is None:
        from transformers import BartForConditionalGeneration, BartTokenizer
        print("  Loading summarisation model (facebook/bart-large-cnn)...")
        _summariser = {
            "tokenizer": BartTokenizer.from_pretrained("facebook/bart-large-cnn"),
            "model":     BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn"),
        }
    return _summariser


def _get_responder():
    global _t5_model, _t5_tokenizer
    if _t5_model is None:
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        print("  Loading text2text model (google/flan-t5-base)...")
        _t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
        _t5_model     = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
    return _t5_tokenizer, _t5_model


# ---------------------------------------------------------------------------
# Step 16: Summarisation
# ---------------------------------------------------------------------------

def summarise_review(text: str,
                     max_new_tokens: int = 80,
                     min_new_tokens: int = 30) -> str:
    """Summarise a long review to ~50 words using BART."""
    m = _get_summariser()
    tokenizer = m["tokenizer"]
    model     = m["model"]

    truncated = " ".join(str(text).split()[:900])

    inputs = tokenizer(
        truncated,
        return_tensors="pt",
        max_length=1024,
        truncation=True,
    )
    summary_ids = model.generate(
        inputs["input_ids"],
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()


def summarise_batch(reviews: list, max_new_tokens: int = 80) -> list:
    return [summarise_review(r, max_new_tokens) for r in reviews]


# ---------------------------------------------------------------------------
# Step 17: Service representative response
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "You are a helpful customer service representative for a home appliance company. "
    "A customer left the following review: \"{review}\"\n"
    "Write a professional, empathetic response addressing their concern in 2-3 sentences."
)


def generate_service_response(review_text: str) -> str:
    """Generate a service-rep response using Flan-T5."""
    tokenizer, model = _get_responder()
    prompt = PROMPT_TEMPLATE.format(review=str(review_text)[:500])

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True,
    )
    output_ids = model.generate(
        inputs["input_ids"],
        max_new_tokens=120,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Helpers to select reviews
# ---------------------------------------------------------------------------

def select_long_reviews(df,
                         text_col: str = "reviewText",
                         n: int = 10,
                         min_words: int = 100,
                         seed: int = 42):
    long = df[df[text_col].apply(lambda x: len(str(x).split()) > min_words)].copy()
    if len(long) < n:
        return long
    return long.sample(n=n, random_state=seed).reset_index(drop=True)


def select_question_review(df,
                            text_col: str = "reviewText",
                            seed: int = 42):
    questions = df[df[text_col].astype(str).str.contains(r"\?", na=False)]
    if len(questions) == 0:
        neg = df[df["sentiment_label"] == "negative"] if "sentiment_label" in df.columns else df
        return neg.sample(1, random_state=seed).iloc[0]
    return questions.sample(1, random_state=seed).iloc[0]
