import html
import os
import re

import joblib
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "bert_best")
STYLES = ["romanticism", "realism", "naturalism", "modernism"]
STYLE_NAMES = ["Romanticism", "Realism", "Naturalism", "Modernism"]

# The same values as in the notebook
WORDS_PER_PASSAGE = 350
PASSAGES_PER_BOOK = 30
MAX_LENGTH = 512
BATCH_SIZE = 8
NAME_PLACEHOLDER = "Name"
CAPITAL_PATTERN = r"\b[A-Z][a-z]+\b"

MIN_WORDS = 50
PREVIEW_CHARACTERS = 600


# Text preparation (from notebook)

def clean_text(text):
    # keep only the book itself, between the Gutenberg header and footer
    start = re.search(r"\*\*\* ?START OF[^\n]*", text)
    if start is not None:
        text = text[start.end():]
    end = re.search(r"\*\*\* ?END OF", text)
    if end is not None:
        text = text[:end.start()]
    text = re.sub(r"\[Illustration[^\]]*\]", " ", text)
    text = text.replace("_", "")
    kept_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        is_short = len(stripped) < 60
        # drop headings: lines without lowercase letters (CHAPTER IV, XII, ...) and "Chapter 3" style lines
        if is_short and stripped != "" and re.search("[a-z]", stripped) is None:
            continue
        if is_short and re.match(r"(chapter|book|part|volume|letter|section)\b", stripped, re.IGNORECASE):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def make_passages(text, max_passages):
    words = text.split()
    n = len(words)
    # skip the first and last 3% (title page, contents, preface, notes)
    words = words[int(0.03 * n):int(0.97 * n)]
    chunks = []
    for start in range(0, len(words) - WORDS_PER_PASSAGE + 1, WORDS_PER_PASSAGE):
        chunks.append(" ".join(words[start:start + WORDS_PER_PASSAGE]))
    if len(chunks) <= max_passages:
        return chunks
    step = len(chunks) / max_passages
    picked = []
    for i in range(max_passages):
        picked.append(chunks[int(i * step)])
    return picked


def mask_names(text, kept_words):
    def replace(match):
        if match.group(0) in kept_words:
            return match.group(0)
        return NAME_PLACEHOLDER
    return re.sub(CAPITAL_PATTERN, replace, text)


# Models

@st.cache_resource
def load_bert():
    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        return None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    masking = False
    kept_words = set()
    masking_file = os.path.join(MODEL_DIR, "name_masking.txt")
    if os.path.exists(masking_file):
        f = open(masking_file)
        masking = f.read().strip() == "True"
        f.close()
    words_file = os.path.join(MODEL_DIR, "kept_capitalized_words.txt")
    if masking and os.path.exists(words_file):
        f = open(words_file, encoding="utf-8")
        kept_words = set(f.read().split("\n"))
        f.close()
    return [tokenizer, model, masking, kept_words]


@st.cache_resource
def load_saved_model(file_name):
    # returns [vectorizer, classifier] saved by the notebook, or None
    path = os.path.join(MODEL_DIR, file_name)
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def text_to_passages(text):
    text = clean_text(text)
    words = text.split()
    if len(words) <= WORDS_PER_PASSAGE:
        passages = [" ".join(words)]
    else:
        passages = make_passages(text, PASSAGES_PER_BOOK)
    if len(passages) == 0:
        passages = [" ".join(words)]
    return passages, len(words)


def bert_probs(bert, passages):
    tokenizer = bert[0]
    model = bert[1]
    if bert[2]:
        passages = [mask_names(p, bert[3]) for p in passages]
    all_probs = []
    for start in range(0, len(passages), BATCH_SIZE):
        encoded = tokenizer(passages[start:start + BATCH_SIZE], truncation=True, max_length=MAX_LENGTH,
                            padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]).logits
        all_probs.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(all_probs).mean(axis=0)


def saved_model_probs(saved, passages):
    vectorizer = saved[0]
    classifier = saved[1]
    probs = np.zeros((len(passages), len(STYLES)))
    probs[:, classifier.classes_] = classifier.predict_proba(vectorizer.transform(passages))
    return probs.mean(axis=0)


def predict(model_name, passages):
    if model_name == "BERT":
        return bert_probs(load_bert(), passages)
    if model_name == "Naive Bayes":
        return saved_model_probs(load_saved_model("naive_bayes.joblib"), passages)
    return saved_model_probs(load_saved_model("tfidf_logistic.joblib"), passages)


# UI

CSS = """
<style>
.be-sub {color:#5F6B64; font-size:1.05rem; margin-top:-0.6rem; margin-bottom:0.4rem;}
.be-model {color:#5F6B64; font-size:0.85rem; margin-bottom:-0.2rem;}
.be-style {font-size:1.9rem; font-weight:700; line-height:1.2; margin:0.1rem 0 0.2rem;}
.be-note {color:#5F6B64; font-size:0.85rem; margin-top:0.8rem;}
.be-warn {color:#7A4B12; font-size:0.9rem; margin-top:0.4rem;}
.be-shelf {margin:1.1rem 0 0 0.6rem; width:max-content;}
.be-books {display:flex; align-items:flex-end; gap:22px;}
.be-col {display:flex; flex-direction:column; align-items:center; justify-content:flex-end; height:100%; width:56px;}
.be-pct {font-size:0.95rem; margin-bottom:4px;}
.be-spine {width:100%; background:#D3DDD6; border-radius:3px 3px 0 0; position:relative;}
.be-spine.top {background:#24533F;}
.be-band {position:absolute; left:0; right:0; height:2px; background:#B9C8BE;}
.be-spine.top .be-band {background:#4E7A66;}
.be-board {height:5px; background:#8FA497; border-radius:1px; margin:0 -12px;}
.be-labels {display:flex; gap:22px; margin-top:6px;}
.be-label {width:56px; text-align:center; font-size:0.8rem; color:#33403A; white-space:nowrap; display:flex; justify-content:center;}
.be-table {border-collapse:collapse; margin-top:0.6rem; width:100%;}
.be-table th {font-weight:600; font-size:0.82rem; color:#5F6B64; text-align:left; padding:0 0 6px; border:none;}
.be-table td {padding:8px 0; border:none; border-top:1px solid #E2E8E3; vertical-align:middle;}
.be-mini {display:inline-flex; align-items:flex-end; gap:3px; height:28px; border-bottom:2px solid #8FA497; padding:0 3px;}
.be-mini span {width:9px; background:#D3DDD6; border-radius:1px 1px 0 0;}
.be-mini span.top {background:#24533F;}
.be-passage {line-height:1.6;}
</style>
"""


def percent(p):
    return int(round(float(p) * 100))


def shelf_html(probs):
    top = int(np.argmax(probs))
    columns = ""
    labels = ""
    for k in range(len(STYLES)):
        height = max(4, int(round(float(probs[k]) * 120)))
        spine_class = "be-spine top" if k == top else "be-spine"
        bands = ""
        if height >= 40:
            bands = '<div class="be-band" style="top:11px"></div><div class="be-band" style="top:17px"></div>'
        columns += ('<div class="be-col"><div class="be-pct">' + str(percent(probs[k])) + '%</div>'
                    '<div class="' + spine_class + '" style="height:' + str(height) + 'px">' + bands + '</div></div>')
        labels += '<div class="be-label">' + STYLE_NAMES[k] + '</div>'
    tallest = max(4, int(round(float(np.max(probs)) * 120)))
    return ('<div class="be-shelf"><div class="be-books" style="height:' + str(tallest + 28) + 'px">' + columns +
            '</div><div class="be-board"></div>'
            '<div class="be-labels">' + labels + '</div></div>')


def mini_shelf_html(probs):
    top = int(np.argmax(probs))
    spines = ""
    for k in range(len(STYLES)):
        height = max(2, int(round(float(probs[k]) * 26)))
        spine_class = ' class="top"' if k == top else ""
        spines += '<span' + spine_class + ' style="height:' + str(height) + 'px" title="' + STYLE_NAMES[k] + ' ' + str(percent(probs[k])) + '%"></span>'
    return '<span class="be-mini">' + spines + '</span>'


def passages_note(n_passages, word_count):
    note = "Based on 1 passage."
    if n_passages > 1:
        note = "Averaged over " + str(n_passages) + " passages of about " + str(WORDS_PER_PASSAGE) + " words."
    if word_count < MIN_WORDS:
        note = note + '</div><div class="be-warn">Only ' + str(word_count) + " words. Results on such short texts are not reliable."
    return '<div class="be-note">' + note + '</div>'


def show_user(message):
    # message = ["user", text, source, word_count]
    text = " ".join(clean_text(message[1]).split())
    shown = html.escape(text[:PREVIEW_CHARACTERS], quote=False)
    if len(text) > PREVIEW_CHARACTERS:
        shown = shown + " ..."
    st.markdown('<div class="be-passage">' + shown + '</div>', unsafe_allow_html=True)
    st.caption(message[2] + ", " + format(message[3], ",") + " words")


def show_answer(message):
    # message = ["answer", model_name, probs, n_passages, word_count]
    probs = np.array(message[2])
    order = np.argsort(-probs)
    best = int(order[0])
    second = int(order[1])
    sentence = (message[1] + " gives " + STYLES[best] + " " + str(percent(probs[best])) + "%. " +
                STYLE_NAMES[second] + " is second with " + str(percent(probs[second])) + "%.")
    st.markdown('<div class="be-model">' + message[1] + '</div><div class="be-style">' + STYLE_NAMES[best] +
                '</div><div>' + sentence + '</div>' + shelf_html(probs) + passages_note(message[3], message[4]),
                unsafe_allow_html=True)


def show_comparison(message):
    # message = ["compare", model_names, list of probs, n_passages, word_count]
    model_names = message[1]
    choices = [int(np.argmax(p)) for p in message[2]]
    if len(set(choices)) == 1:
        sentence = "All " + str(len(model_names)) + " models choose " + STYLES[choices[0]] + " for this text."
    else:
        parts = [model_names[k] + " chooses " + STYLES[choices[k]] for k in range(len(model_names))]
        sentence = "The models disagree. " + ", ".join(parts[:-1]) + " and " + parts[-1] + "."
    rows = ""
    for k in range(len(model_names)):
        probs = np.array(message[2][k])
        rows += ('<tr><td>' + model_names[k] + '</td><td>' + STYLE_NAMES[choices[k]] + '</td><td>' +
                 str(percent(probs[choices[k]])) + '%</td><td>' + mini_shelf_html(probs) + '</td></tr>')
    table = ('<table class="be-table"><tr><th>Model</th><th>Choice</th><th>Confidence</th><th>All four styles</th></tr>'
             + rows + '</table>')
    st.markdown('<div class="be-model">Compare all</div><div>' + sentence + '</div>' + table +
                passages_note(message[3], message[4]), unsafe_allow_html=True)


st.set_page_config(page_title="BookEra", page_icon=":material/menu_book:")
st.markdown(CSS, unsafe_allow_html=True)

bert = load_bert()
available = []
if load_saved_model("naive_bayes.joblib") is not None:
    available.append("Naive Bayes")
if load_saved_model("tfidf_logistic.joblib") is not None:
    available.append("TF-IDF")
if bert is not None:
    available.append("BERT")
if len(available) == 0:
    st.error("No model found in " + MODEL_DIR + ". Put the bert_best folder from the notebook next to app.py.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("**How it works**")
    st.markdown("The text is cut into passages of about " + str(WORDS_PER_PASSAGE) +
                " words. The model scores each passage, and the app averages the scores.")
    st.markdown("**Models**")
    st.markdown("**Naive Bayes** counts which words appear.\n\n"
                "**TF-IDF** weighs words by how rare they are and uses logistic regression.\n\n"
                "**BERT** is a fine-tuned language model that reads each passage in context.")

st.title("BookEra", anchor=False)
st.markdown('<div class="be-sub">Paste a passage from a novel and see which literary movement it reads like.</div>',
            unsafe_allow_html=True)

options = list(available)
if len(available) > 1:
    options.append("Compare all")
default = "BERT" if "BERT" in options else options[0]
choice = st.segmented_control("Model", options, default=default)
if choice is None:
    choice = default
missing = [name for name in ["Naive Bayes", "TF-IDF", "BERT"] if name not in available]
if len(missing) > 0:
    st.caption("Not available: " + ", ".join(missing) + ". See the README for how to save these models.")

with st.chat_message("assistant", avatar=":material/menu_book:"):
    st.markdown("Paste a page or more from a novel, or attach the whole book as a .txt file.")

for message in st.session_state.messages:
    if message[0] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            show_user(message)
    else:
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            if message[0] == "answer":
                show_answer(message)
            else:
                show_comparison(message)

submission = st.chat_input("Paste a passage, or attach a .txt file", accept_file=True, file_type=["txt"])
if submission:
    text = submission.text
    source = "Pasted text"
    if len(submission.files) > 0:
        text = submission.files[0].getvalue().decode("utf-8", errors="replace")
        source = submission.files[0].name
    passages, word_count = text_to_passages(text)
    if word_count == 0:
        st.toast("The text is empty. Paste a passage or attach a .txt file.")
        st.stop()

    st.session_state.messages.append(["user", text, source, word_count])
    with st.spinner("Reading the text..."):
        if choice == "Compare all":
            all_probs = [predict(name, passages).tolist() for name in available]
            st.session_state.messages.append(["compare", list(available), all_probs, len(passages), word_count])
        else:
            probs = predict(choice, passages)
            st.session_state.messages.append(["answer", choice, probs.tolist(), len(passages), word_count])
    st.rerun()
