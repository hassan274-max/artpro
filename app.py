# ========================== Imports ==========================
import os
import time
import base64
import hashlib
import random
import urllib.parse
from io import BytesIO
import uuid
import re
from typing import Optional, Tuple

import requests
import pandas as pd
import streamlit as st
from PIL import Image

# ---- Supabase (Postgres + Storage) ----
from supabase import create_client, Client

# =================== MUST be the first Streamlit command ===================
st.set_page_config(
    page_title="ðŸ§  Multimodal Text-to-Image & Aesthetical Evaluator Studio",
    layout="centered"
)

# ===================== Free LLM via Pollinations ======================
# Text endpoint; no API key needed.
POLLINATIONS_CHAT_URL = "https://text.pollinations.ai"
DEFAULT_LLM_MODEL = "openai"   # try "mistral" or "llama"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0 Safari/537.36"
)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
})


def pollinations_chat(
    user_content: str,
    system_content: Optional[str] = None,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.9,
    seed: Optional[int] = None,
    timeout: int = 60,
) -> str:
    """Minimal OpenAI-compatible chat with Pollinations (no key)."""
    messages = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = seed

    try:
        # Direct text generation request
        r = SESSION.get(
            f"{POLLINATIONS_CHAT_URL}/{urllib.parse.quote(user_content)}",
            params={"model": model},
            timeout=timeout
        )
        r.raise_for_status()
        return r.text.strip()
    except Exception as e:
        return f"[LLM temporarily unavailable: {e}]"

# =================== Secrets helper ===================
def get_secret(section, key, env_name):
    # Try st.secrets first; if not available (e.g., Zeabur), fall back to env var
    try:
        return st.secrets[section][key]
    except Exception:
        val = os.environ.get(env_name)
        if not val:
            raise RuntimeError(f"Missing secret: {section}.{key} (env {env_name})")
        return val

# ======================= Supabase client ======================
# NOTE: For production, store the Service Role key in st.secrets or env var.
# Example usage:
#   SUPABASE_URL = get_secret("supabase", "url", "SUPABASE_URL")
#   SUPABASE_SERVICE_ROLE_KEY = get_secret("supabase", "service_role_key", "SUPABASE_SERVICE_ROLE_KEY")
# Keeping the original values for continuity; replace with the secure approach above.
SUPABASE_URL = "https://ujxtwmldiktpvtjgtqga.supabase.co"
SUPABASE_SERVICE_ROLE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InVqeHR3bWxkaWt0cHZ0amd0cWdhIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1NDk1NDcxNSwiZXhwIjoyMDcwNTMwNzE1fQ.tthkaDpzgZQ9q4_jRCotI4gDY0QpUmwN-ZppcXJOEQE"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

# =================== Auth & History helpers ===================
def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def load_users() -> dict:
    res = supabase.table("users").select("username,password_hash").execute()
    rows = res.data or []
    return {r["username"]: r["password_hash"] for r in rows}

def upsert_user(username: str, password_hash: str) -> bool:
    supabase.table("users").upsert({"username": username, "password_hash": password_hash}).execute()
    return True

def load_history(username: str):
    res = (
        supabase.table("histories")
        .select("prompt,improved,time,image_url,evaluation_factors")
        .eq("username", username)
        .order("created_at", desc=True)
        .limit(500)
        .execute()
    )
    rows = res.data or []
    out = []
    for r in rows:
        out.append({
            "prompt":   r.get("prompt",""),
            "improved": r.get("improved",""),
            "time":     r.get("time",""),
            "image":    r.get("image_url",""),
            "evaluation_factors": r.get("evaluation_factors",""),
        })
    return out

def append_history(username: str, prompt: str, improved: str, timestamp_str: str, image_url: Optional[str], improved_eval: Optional[str]):
    supabase.table("histories").insert({
        "username": username,
        "prompt": prompt,        # store ENGLISH
        "improved": improved,    # store ENGLISH
        "time": timestamp_str,
        "image_url": image_url or "",
        "evaluation_factors": improved_eval or ""
    }).execute()

def load_all_histories_df() -> pd.DataFrame:
    res = supabase.table("histories").select("*").order("created_at", desc=True).limit(500).execute()
    rows = res.data or []
    return pd.DataFrame(rows)

# ------------- Image upload to Supabase Storage --------------
def upload_image_and_get_url(username, image) -> Optional[str]:
    if image is None:
        return None
    buf = BytesIO()
    image.save(buf, "PNG")
    data = buf.getvalue()
    filename = f"{username}/{int(time.time())}-{uuid.uuid4().hex}.png"
    supabase.storage.from_("images").upload(filename, data, {"content-type": "image/png"})
    pub = supabase.storage.from_("images").get_public_url(filename)
    return pub["publicUrl"] if isinstance(pub, dict) else pub

# (For backward compat if you ever had base64)
def base64_to_image(b64: str) -> Image.Image:
    return Image.open(BytesIO(base64.b64decode(b64)))

# =================== Language detection & translation ===================
def looks_chinese(text: str) -> bool:
    # quick heuristic for CJK Unified Ideographs
    return any('\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf' for ch in text)


def translate_to_english(text: str) -> str:
    """Translate (e.g., Chinese) -> clear English prompt (no added content)."""
    system = (
        "Translate the following into clear, natural English suitable for an image generation prompt. "
        "Preserve all visual details; do not add new elements."
    )
    out = pollinations_chat(text, system_content=system, model=DEFAULT_LLM_MODEL, temperature=0.9)
    return out or text

# =================== Constraint helpers (preserve key details) ===================
import string

STOPWORDS = {
    "a","an","the","and","or","but","of","for","with","without","to","in","on","at","by","from",
    "is","are","was","were","be","being","been","as","that","this","those","these","it","its",
    "into","over","under","near","next","up","down","out","very","so","such","than","then",
    "there","here","his","her","their","our","your","my","i","you","we","they"
}


def _normalize(s: str) -> str:
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _squash(s: str) -> str:
    # helps match variations like "text book" vs "textbook"
    return re.sub(r"[\s\-]+", "", _normalize(s))


def _stemish(token: str) -> str:
    # ultra-light stemmer for matching "hold/holding/holds", "students/student", etc.
    token = _normalize(token)
    token = re.sub(r"(ing|ed|es|s)$", "", token)
    return token


def extract_must_keep_phrases(text: str) -> list[str]:
    """
    Pull clauses that usually encode relationships we can't lose:
    holding/carrying/wearing/with/in/on/under/next to/full of/... 
    Also keeps the first short subject clause.
    """
    t = text.strip()
    clauses = re.split(r"[;,.]|(?:\s+\band\b\s+)", t, flags=re.IGNORECASE)
    keep = []
    key_re = re.compile(r"\b(holding|carrying|wearing|with|in|on|under|over|beside|next to|riding|full of)\b", re.I)
    for c in clauses:
        c = c.strip()
        if not c:
            continue
        if key_re.search(c):
            keep.append(c)
    # Ensure we keep the main subject short phrase (first ~10 words)
    head = " ".join(t.split()[:10]).strip()
    if head and head not in keep:
        keep.insert(0, head)
    # Deduplicate (normalized)
    seen = set()
    dedup = []
    for p in keep:
        key = _normalize(p)
        if key and key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup[:6]  # keep it short for the model


def extract_core_keywords(text: str) -> list[str]:
    """
    Fallback keywords we expect to survive (kid, textbook, classroom, students...).
    """
    words = [_normalize(w) for w in re.findall(r"\b[\w\-']+\b", text)]
    content = [w for w in words if len(w) > 2 and w not in STOPWORDS]
    # rank by frequency
    freq = {}
    for w in content:
        freq[_stemish(w)] = freq.get(_stemish(w), 0) + 1
    # top 6 stems -> pick canonical tokens seen first
    top_stems = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:6]
    chosen = []
    chosen_stems = {s for s, _ in top_stems}
    for w in content:
        if _stemish(w) in chosen_stems and w not in chosen:
            chosen.append(w)
    return chosen


def _phrase_present(candidate: str, phrase: str) -> bool:
    """
    Check presence with a few heuristics:
    - normalized substring
    - 'squashed' (no spaces/hyphens) substring for textbook/text book
    - all stemmed tokens present
    """
    c_norm = _normalize(candidate)
    p_norm = _normalize(phrase)
    if p_norm and p_norm in c_norm:
        return True
    if _squash(phrase) in _squash(candidate):
        return True
    # stemmed bag check
    c_tokens = {_stemish(t) for t in re.findall(r"\b[\w\-']+\b", c_norm)}
    p_tokens = {_stemish(t) for t in re.findall(r"\b[\w\-']+\b", p_norm) if t not in STOPWORDS}
    return p_tokens.issubset(c_tokens)


def enforce_constraints(original_text: str, candidate_prompt: str, max_fixes: int = 2) -> str:
    """
    Ensure candidate keeps must-keep phrases and core keywords.
    If missing, ask the LLM to revise STRICTLY to include them.
    """
    must_keep = extract_must_keep_phrases(original_text)
    core_keys = extract_core_keywords(original_text)

    def missing_items(cand: str):
        miss_phrases = [p for p in must_keep if not _phrase_present(cand, p)]
        miss_keywords = [k for k in core_keys if not _phrase_present(cand, k)]
        return miss_phrases, miss_keywords

    cand = candidate_prompt
    for _ in range(max_fixes):
        miss_p, miss_k = missing_items(cand)
        if not miss_p and not miss_k:
            return cand
        fix_prompt = (
            "Revise the following improved image prompt so it remains natural and vivid, "
            "but MUST include the exact missing details listed. Do not remove or replace any concrete entities "
            "from the original. Keep style/lighting/composition enhancements, but preserve all content.\n\n"
            f"Original (Level 1) text:\n{original_text}\n\n"
            f"Current improved prompt:\n{cand}\n\n"
            f"Missing phrases to include verbatim (if any): {miss_p}\n"
            f"Missing keywords to include naturally: {miss_k}\n\n"
            "Return ONLY the revised prompt, no commentary."
        )
        cand = pollinations_chat(fix_prompt, model=DEFAULT_LLM_MODEL, temperature=0.6)
        if not cand:
            break

    # Last-resort tiny nudge: append a short clause to guarantee presence
    miss_p, miss_k = missing_items(cand)
    if miss_p or miss_k:
        add_on = []
        if miss_p:
            add_on.append("; ".join(miss_p[:2]))
        if miss_k:
            add_on.append("; ".join(miss_k[:3]))
        cand = (cand.rstrip(". ") + ". " + "Ensure: " + "; ".join(add_on) + ".").strip()
    return cand

# =================== Image generation helper ==================

def _open_image_safe(content: bytes) -> Optional[Image.Image]:
    try:
        img = Image.open(BytesIO(content))
        # Some servers send webp; Pillow supports it generally
        img.load()
        return img
    except Exception:
        return None


def generate_image(prompt: str, width: int = 768, height: int = 768, max_tries: int = 3) -> Tuple[Optional[Image.Image], str, Optional[str]]:
    """Try a few Pollinations endpoints/params; return (image, method_name, url_used)."""
    prompt_clean = prompt.strip()
    encoded = urllib.parse.quote(prompt_clean[:800])  # keep URL sane

    candidates = [
        {
            "name": "image.pollinations.ai",
            "url": f"https://image.pollinations.ai/prompt/{encoded}",
            "params": {"width": width, "height": height, "seed": random.randint(1, 100000)},
        },
        {
            "name": "image.pollinations.ai-simple",
            "url": f"https://image.pollinations.ai/prompt/{encoded}",
            "params": {"width": width, "height": height},
        },
        {
            "name": "image.pollinations.ai-fallback",
            "url": f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}",
            "params": {},
        },
    ]

    for attempt in range(max_tries):
        for m in candidates:
            try:
                r = SESSION.get(m["url"], params=m["params"], timeout=45)
                if r.status_code == 200:
                    # Some gateways don't set content-type correctly; trust by size & decode
                    if len(r.content) > 2048:
                        img = _open_image_safe(r.content)
                        if img is not None:
                            return img, m["name"], r.url
            except Exception:
                continue
    return None, "All methods failed", None

# ==================== LLM helper functions (via Pollinations) ====================

def determine_level(text: str):
    prompt = (
        "Using our advanced hierarchical prompt quality taxonomy:\n\n"
        "Level 1 (Deficient State) Examples:\n"
        "1. 'A beautiful sunset' (Too vague, lacks specifics)\n"
        "2. 'A red and blue monochrome scene' (Contradictory)\n"
        "3. 'A photo of mountains without any style or lighting info' (Missing dimensions)\n\n"
        "Level 2 (Stabilized State) Examples:\n"
        "1. 'A misty mountain valley at dawn, painted in Hudson River School style, where golden sunlight breaks through "
        "clouds, illuminating the rich autumn colors of the forest below. Atmospheric perspective creates layers of "
        "depth from the detailed foreground foliage to the blue-tinted distant peaks.'\n\n"
        "2. 'A contemporary urban scene captured in high-contrast street photography style. A well-dressed businessman "
        "walks through a shaft of warm afternoon light between towering glass skyscrapers, casting long shadows on the "
        "rain-slicked pavement. The composition follows the golden ratio, with leading lines drawing focus to the subject.'\n\n"
        "Evaluation Criteria:\n"
        "Level 1 (Deficient) if ANY of:\n"
        "- Uses vague descriptors without specifics\n"
        "- Contains contradictions\n"
        "- Missing key dimensions\n"
        "- Any dimension scores â‰¤5\n"
        "- Average score < 8\n\n"
        "Level 2 (Stabilized) requires ALL of:\n"
        "- Rich, specific details in all dimensions\n"
        "- No contradictions\n"
        "- Clear artistic vision\n"
        "- All dimensions score â‰¥8\n"
        "- Average score â‰¥8\n\n"
        "Evaluate this prompt and return ONLY 'Level 1 (Bad)' or 'Level 2 (Good)':\n\n"
        f"Prompt: {text}"
    )
    try:
        res = pollinations_chat(prompt, model=DEFAULT_LLM_MODEL, temperature=0.9)
        return "Level 2 (Good)" if ("Level 2" in (res or "")) else "Level 1 (Bad)"
    except Exception as e:
        st.error(f"Level determination failed: {e}")
        return "Level 1 (Bad)"


def improve_text(text: str, max_attempts: int = 3):
    """Improve while STRICTLY preserving key entities/relations from the original."""
    current_text = text
    for attempt in range(max_attempts):
        prompt = (
            f"You are an expert in improving artistic descriptions using our recursive refinement framework.\n\n"
            f"This is improvement attempt {attempt + 1} of {max_attempts}.\n\n"
            "CRITICAL CONSTRAINTS (must obey):\n"
            "â€¢ Do NOT drop or alter concrete entities, roles, or relationships from the original text.\n"
            "â€¢ If the original mentions objects being held/worn/located (e.g., 'kid holding a textbook', "
            "'in a classroom full of students'), those MUST remain.\n"
            "â€¢ Keep the scene identity intact; only enrich clarity, lighting, style, composition, and sensory detail.\n\n"
            "Improvement Process:\n"
            "1) Add specific colors; 2) Enhance lighting; 3) Layer composition; 4) Engage senses; 5) Emotive tone; "
            "6) Maintain consistency across elements.\n\n"
            f"Original Text: {text}\n\n"
            "Output ONLY the improved prompt (no headings, no lists), make sure to have the original prompt text details."
        )
        try:
            candidate = pollinations_chat(prompt, model=DEFAULT_LLM_MODEL, temperature=0.9).strip()
            if not candidate:
                candidate = current_text
        except Exception:
            candidate = current_text

        # Enforce preservation of key details from the original L1 text
        candidate = enforce_constraints(text, candidate, max_fixes=2)
        current_text = candidate

    return current_text


def evaluate_factors(text: str):
    prompt = ("You are an expert in evaluating artistic prompts using our sophisticated multi-dimensional framework.\n\n"
        "Evaluation Framework:\n"
        "Score each factor using specific sub-criteria (0-10 scale):\n\n"
        "1. Color:\n"
        "â€¢ Clarity: Specificity of hues/tones\n"
        "â€¢ Harmony: Palette relationships\n"
        "â€¢ Imagery: Visual impact of colors\n"
        "â€¢ Emotion: Mood conveyed by colors\n"
        "â€¢ Novelty: Unique color usage\n"
        "â€¢ Consistency: Coherent palette\n\n"
        "2. Style:\n"
        "â€¢ Clarity & Precision: Clear, exact phrasing\n"
        "â€¢ Imagery & Descriptiveness: Sensory details\n"
        "â€¢ Harmony & Flow: Sentence rhythm\n"
        "â€¢ Creativity & Originality: Fresh expression\n"
        "â€¢ Emotional Resonance: Feeling evoked\n\n"
        "3. Composition:\n"
        "â€¢ Balance of Elements: Distribution\n"
        "â€¢ Hierarchy & Focus: Clear subject\n"
        "â€¢ Spatial Depth: FG/MG/BG layers\n"
        "â€¢ Proportion & Scale: Natural sizing\n"
        "â€¢ Rhythm & Flow: Scene progression\n\n"
        "4. Light:\n"
        "â€¢ Clarity of Source: Light origin\n"
        "â€¢ Intensity & Contrast: Brightness range\n"
        "â€¢ Direction & Placement: Light position\n"
        "â€¢ Mood & Atmosphere: Lighting mood\n"
        "â€¢ Consistency & Harmony: Unified lighting\n\n"
        "5. Characteristics:\n"
        "â€¢ Clarity of Intent: Clear scenario\n"
        "â€¢ Imagery & Sensory Appeal: Rich details\n"
        "â€¢ Originality & Creativity: Fresh approach\n"
        "â€¢ Emotional Resonance: Feeling depth\n"
        "â€¢ Structural Coherence: United elements\n\n"
        "Example Analysis:\n"
        "Poor prompt: 'People are talking and enjoying in the train.'\n"
        "Scores: Color=1.3 (no specifics), Style=2.8 (basic), Composition=3.0 (minimal), Light=1.4 (absent), Characteristics=3.6 (plain)\n\n"
        "Good prompt: 'Sunlight pours through wide train windows, illuminating passengers in warm amber light as they laugh and share stories. "
        "The polished metal walls reflect flashes of gold, while the steady rhythm of wheels underscores the joyful chatter filling the carriage.'\n"
        "Scores: Color=8.3 (rich amber/gold), Style=8.8 (vivid), Composition=8.8 (layered), Light=9.0 (clear source/effects), Characteristics=8.8 (engaging)\n\n"
        "Evaluate each factor with subscores and detailed reasoning. Then calculate factor averages and overall average.\n"
        f"Prompt: {text}"
    )
    try:
        return pollinations_chat(prompt, model=DEFAULT_LLM_MODEL, temperature=0.9)
    except Exception as e:
        st.error(f"Evaluation failed: {e}")
        return "Evaluation temporarily unavailable."


def calculate_average_score(evaluation_text: str) -> float:
    """Extract 'Overall Average' or compute average from named factors."""
    m = re.search(r'Overall\s*Average[^0-9]*([0-9]+(?:\.[0-9]+)?)', evaluation_text, re.IGNORECASE)
    if m:
        return float(m.group(1))

    factors = ['Color', 'Style', 'Composition', 'Light', 'Characteristics']
    vals = []
    for f in factors:
        fm = re.search(fr'{f}[^0-9]*([0-9]+(?:\.[0-9]+)?)', evaluation_text, re.IGNORECASE)
        if fm:
            vals.append(float(fm.group(1)))
    if vals:
        return sum(vals) / len(vals)

    mm = re.findall(r'=\s*([0-9]+(?:\.[0-9]+)?)\s*$', evaluation_text, re.MULTILINE)
    if mm:
        return float(mm[-1])
    return 0.0

# ============================ UI =============================
st.markdown("""
<style>
/* Base theme tweaks */
body, .main, .block-container { background: #181c20 !important; }
.main-title { font-size:2.6rem; font-weight:800; margin-bottom:0.1em; letter-spacing:-1px; color:#4F8BF9; }
.subtitle { font-size:1.15rem; color:#bbb; margin-bottom:2em; }
.section-title { font-size:1.1rem; font-weight:600; margin-top:1.5em; color:#4F8BF9; }
.stButton>button { font-size:1.1rem; font-weight:600; background:#4F8BF9; color:white; border-radius:8px; }
.stDownloadButton>button { background:#2ecc71; color:white; border-radius:8px; }
.stTextArea textarea { font-size:1.05rem; }
.sidebar-title { font-size:1.5rem; font-weight:700; color:#4F8BF9; margin-bottom:0.5em; }
.sidebar-hr { border: none; border-top: 1px solid #333; margin: 1em 0; }

/* NEW: Result wrapper & cards */
.result-wrapper {
  max-height: 75vh;
  overflow-y: auto;
  padding: .25rem 0 1rem 0;
  border: 1px solid #2a2f36;
  border-radius: 12px;
  background: #101418;
}
.result-card {
  background: #1e232b;
  border: 1px solid #2a2f36;
  border-radius: 12px;
  padding: 1rem 1.2rem;
  margin: 1rem;
  scroll-margin-top: 72px;
}
.section-heading { margin: 0 0 .5rem 0; line-height: 1.3; }
.subheading { margin: .75rem 0 .25rem 0; font-weight: 600; color:#d9e1ff; }

/* Chips / badges */
.chip {
  display:inline-block; padding:.2rem .55rem; border-radius:999px;
  font-size:.8rem; margin-right:.5rem; border:1px solid; opacity:.95;
}
.chip-l1 { color:#ff6b6b; border-color:#ff6b6b33; background:#ff6b6b14; }
.chip-l2 { color:#2ecc71; border-color:#2ecc7133; background:#2ecc7118; }
.chip-attempt { color:#f1c40f; border-color:#f1c40f33; background:#f1c40f18; }

/* Sticky jump bar */
.sticky-nav {
  position: sticky; top: 0; z-index: 1000;
  padding: .6rem 1rem; margin-top: .5rem;
  background: rgba(24,28,32,0.85);
  backdrop-filter: blur(8px);
  border: 1px solid #2a2f36;
  border-radius: 10px;
}
.sticky-nav a { color:#9bbcff; text-decoration:none; margin-right:.9rem; }
.sticky-nav a:hover { text-decoration: underline; }

/* Tiny helper */
.small { color:#9aa4b2; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">ðŸ§  Multimodal Text-to-Image & Aesthetical Evaluator Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Transform your words into stunning visuals and get instant creative feedback using advanced AI.</div>', unsafe_allow_html=True)


# Session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

# ========== SIDEBAR: Login / Signup / History ==========
with st.sidebar:
    st.markdown('<div class="sidebar-title">ðŸ§  Multimodal Studio</div>', unsafe_allow_html=True)
    if not st.session_state.logged_in:
        tab = st.radio(
            "Select Option",
            ["Login", "Sign Up"],
            horizontal=True,
            label_visibility="collapsed"
        )
        if tab == "Login":
            st.markdown('<div class="section-title">Login</div>', unsafe_allow_html=True)
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pw")
            if st.button("Login"):
                users = load_users()
                if username in users and users[username] == hash_pw(password):
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.success(f"Welcome back, {username}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        else:
            st.markdown('<div class="section-title">Sign Up</div>', unsafe_allow_html=True)
            username = st.text_input("Choose a username", key="signup_user")
            password = st.text_input("Choose a password", type="password", key="signup_pw")
            if st.button("Create account"):
                if not username or not password:
                    st.error("Please enter a username and password.")
                else:
                    users = load_users()
                    if username in users:
                        st.error("Username already exists.")
                    else:
                        upsert_user(username, hash_pw(password))
                        st.success("Account created! Please log in.")
                        st.session_state.logged_in = False
                        st.rerun()
        st.stop()
    else:
        st.markdown(f"<b>Logged in as:</b> <span style='color:#4F8BF9'>{st.session_state.username}</span>", unsafe_allow_html=True)
        if st.button("Log out"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.rerun()

        st.markdown('<hr class="sidebar-hr">', unsafe_allow_html=True)

        if st.session_state.username == "admin":
            st.markdown('<div class="section-title">All Users History (Admin)</div>', unsafe_allow_html=True)
            df_all = load_all_histories_df()
            if df_all.empty:
                st.info("No user histories yet.")
            else:
                for uname in sorted(df_all["username"].unique()):
                    st.markdown(f"<b>User:</b> <span style='color:#4F8BF9'>{uname}</span>", unsafe_allow_html=True)
                    user_slice = df_all[df_all["username"] == uname].head(5)
                    for _, row in user_slice.iterrows():
                        st.markdown(
                            f"<div class='sidebar-history'><b>Prompt:</b> {row.get('prompt','')}<br>"
                            f"<b>Enhanced:</b> {row.get('improved','')}<br>"
                            f"<b>Time:</b> {row.get('time','')}</div>", unsafe_allow_html=True
                        )
                        st.markdown(
                            f"<b>Evaluation Factors:</b> {row.get('evaluation_factors','')}</div>", unsafe_allow_html=True
                        )
                        url = row.get("image_url", "")
                        if isinstance(url, str) and url:
                            st.image(url, caption="Image", width="stretch")
                        st.markdown('<hr class="sidebar-hr">', unsafe_allow_html=True)
        else:
            history = load_history(st.session_state.username)
            st.markdown('<div class="section-title">Prompt History</div>', unsafe_allow_html=True)
            if history:
                for item in history[:10]:
                    st.markdown(
                        f"<div class='sidebar-history'><b>Prompt:</b> {item['prompt']}<br>"
                        f"<b>Enhanced:</b> {item['improved']}<br>"
                        f"<b>Time:</b> {item['time']}</div>", unsafe_allow_html=True
                    )
                    st.markdown(
                        f"<b>Evaluation Factors:</b> {item['evaluation_factors']}</div>", unsafe_allow_html=True
                    )
                    if item.get('image'):
                        st.image(item['image'], caption="Image", width="stretch")
                    st.markdown('<hr class="sidebar-hr">', unsafe_allow_html=True)

# ============================ Main ============================
st.markdown("<div style='height: 1.2rem'></div>", unsafe_allow_html=True)

with st.expander("â„¹ï¸ How to Use ä½¿ç”¨è¯´æ˜Ž", expanded=True):
    st.markdown("""
**English**
1. Describe your idea in the box below.
2. Click **Generate Art** to check quality, enhance, analyze, and generate an image.
3. Download or share your artwork!

**ä¸­æ–‡**
1. åœ¨ä¸‹æ–¹è¾“å…¥ä½ çš„åˆ›æ„æè¿°ã€‚
2. ç‚¹å‡» **ç”Ÿæˆä½œå“**ï¼šç³»ç»Ÿä¼šè¯„ä¼°è´¨é‡ã€ä¼˜åŒ–æç¤ºè¯ã€ç»™å‡ºåˆ†æžå¹¶ç”Ÿæˆå›¾ç‰‡ã€‚
3. ä½ å¯ä»¥ä¸‹è½½æˆ–åˆ†äº«ç”Ÿæˆçš„ä½œå“ã€‚

> å¦‚æžœæ£€æµ‹åˆ°ä¸­æ–‡ï¼Œæˆ‘ä»¬ä¼šè‡ªåŠ¨ç¿»è¯‘ä¸ºåœ°é“è‹±æ–‡ç”¨äºŽç”Ÿæˆä¸Žä¿å­˜åŽ†å²è®°å½•ï¼ˆåŽ†å²ä¸­æ˜¾ç¤ºè‹±æ–‡ï¼‰ã€‚
    """)

st.markdown("---")
st.markdown('<div class="section-title">Describe your idea / æè¿°ä½ çš„åˆ›æ„:</div>', unsafe_allow_html=True)
user_input = st.text_area(
    "",
    height=120,
    placeholder="E.g. A mystical forest with glowing blue flowers under moonlight, impressionist style... / ä¾‹å¦‚ï¼šæœˆå…‰ä¸‹çš„ç¥žç§˜æ£®æž—ï¼Œè“è‰²è§å…‰èŠ±ï¼Œå°è±¡æ´¾é£Žæ ¼â€¦â€¦"
)

# A place to put the sticky jump bar and the scrollable result wrapper after we have results
jump_placeholder = st.empty()
wrapper_open = st.empty()
wrapper_close = st.empty()

if st.button("âœ¨ Generate Art / ç”Ÿæˆä½œå“", type="primary", width="stretch"):
    if not user_input.strip():
        st.warning("Please enter a prompt. / è¯·è¾“å…¥æç¤ºè¯ã€‚")
    else:
        raw_text = user_input.strip()
        # Language detection + translation
        if looks_chinese(raw_text):
            st.info("æ£€æµ‹åˆ°ä¸­æ–‡ï¼Œå·²è‡ªåŠ¨ç¿»è¯‘ä¸ºè‹±æ–‡ç”¨äºŽç”Ÿæˆä¸Žå­˜æ¡£ã€‚Chinese detected; auto-translating to English.")
            en_text = translate_to_english(raw_text)
            st.write("**Translated to English / è‹±æ–‡ç¿»è¯‘ï¼š**")
            st.write(en_text)
        else:
            en_text = raw_text

        with st.spinner("Analyzing your prompt quality... / æ­£åœ¨åˆ†æžä½ çš„æç¤ºè¯è´¨é‡..."):
            level = determine_level(en_text)
            st.info(f"Prompt Quality: {level}")

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        # Open sticky jump nav + scrollable wrapper (we close it at the very end)
        jump_placeholder.markdown(
            """
            <div class="sticky-nav">
              <b>Jump to:</b>
              <a href="#l1-prompt">L1 Prompt</a>
              <a href="#l1-image">L1 Image</a>
              <a href="#l1-eval">L1 Evaluation</a>
              <a href="#l2-prompt">L2 Prompt</a>
              <a href="#l2-image">L2 Image</a>
              <a href="#l2-eval">L2 Evaluation</a>
            </div>
            """,
            unsafe_allow_html=True
        )
        wrapper_open.markdown('<div class="result-wrapper">', unsafe_allow_html=True)

        # =================== If already Level 2 (Good) ===================
        if level == "Level 2 (Good)":
            # ---- Level 2: PROMPT ----
            st.markdown('<div class="result-card" id="l2-prompt">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Level 2</span> Prompt</h3>', unsafe_allow_html=True)
            st.write(en_text)
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 2: IMAGE ----
            st.markdown('<div class="result-card" id="l2-image">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Level 2</span> Image</h3>', unsafe_allow_html=True)
            with st.spinner("Generating image... / æ­£åœ¨ç”Ÿæˆå›¾åƒ..."):
                start_time = time.time()
                image, method, final_url = generate_image(en_text)
                gen_time = time.time() - start_time
                if image:
                    st.image(image, caption=f"Level 2 Image â€¢ Generated in {gen_time:.1f}s via {method}", width="stretch")
                    if final_url:
                        st.caption(f"Source: {final_url}")
                else:
                    st.error("Image generation failed. / å›¾åƒç”Ÿæˆå¤±è´¥ã€‚")
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 2: EVALUATION ----
            st.markdown('<div class="result-card" id="l2-eval">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Level 2</span> Evaluation</h3>', unsafe_allow_html=True)
            with st.spinner("Five-factor analysis... / äº”è¦ç´ åˆ†æž..."):
                evaluation = evaluate_factors(en_text)
            st.code(evaluation)
            avg_score = calculate_average_score(evaluation)
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Improvement loop (if avg < 8) ----
            attempts = 0
            max_rounds = 3
            latest_image = image
            while avg_score < 8.0 and attempts < max_rounds:
                attempts += 1

                # Attempt header card
                st.markdown(f'<div class="result-card" id="l2-attempt-{attempts}">', unsafe_allow_html=True)
                st.markdown(
                    f'<h3 class="section-heading"><span class="chip chip-l2">Level 2</span>'
                    f'<span class="chip chip-attempt">Improvement Attempt {attempts}</span></h3>',
                    unsafe_allow_html=True
                )
                st.markdown(f'<div class="small">Previous average: {avg_score:.2f} &nbsp;â€“&nbsp; Improving...</div>', unsafe_allow_html=True)

                improved_text = improve_text(en_text)

                # Attempt PROMPT
                st.markdown('<div class="subheading">Prompt</div>', unsafe_allow_html=True)
                st.write(improved_text)

                # Attempt IMAGE â€“ **USE IMPROVED PROMPT**
                st.markdown('<div class="subheading">Image</div>', unsafe_allow_html=True)
                with st.spinner("Generating image with improved prompt..."):
                    latest_image, method, final_url = generate_image(improved_text)
                    if latest_image:
                        st.image(latest_image, caption=f"Level 2 â€¢ Improved Attempt {attempts} via {method}", width="stretch")
                        if final_url:
                            st.caption(f"Source: {final_url}")

                # Attempt EVALUATION
                st.markdown('<div class="subheading">Evaluation</div>', unsafe_allow_html=True)
                with st.spinner("Five-factor analysis (improved)..."):
                    evaluation = evaluate_factors(improved_text)
                st.code(evaluation)
                avg_score = calculate_average_score(evaluation)

                st.markdown(f'<div class="small">New average: <b>{avg_score:.2f}</b></div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)  # close attempt card

                # carry forward
                en_text = improved_text

            # Final status
            if avg_score >= 8.0:
                st.success(f"Final average: {avg_score:.2f} âœ…")
            else:
                st.info(f"Best average after {attempts} attempt(s): {avg_score:.2f}")

            url = upload_image_and_get_url(st.session_state.username, latest_image) if 'latest_image' in locals() and latest_image is not None else None
            # store evaluation text we have
            append_history(st.session_state.username, en_text, en_text, timestamp, url, evaluation)

        # =================== If Level 1 (Bad) ===================
        else:
            latest_image = None

            # ---- Level 1: PROMPT ----
            st.markdown('<div class="result-card" id="l1-prompt">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l1">Level 1</span> Prompt</h3>', unsafe_allow_html=True)
            st.write(en_text)
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 1: IMAGE ----
            st.markdown('<div class="result-card" id="l1-image">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l1">Level 1</span> Image</h3>', unsafe_allow_html=True)
            with st.spinner("Generating... / æ­£åœ¨ç”Ÿæˆ..."):
                image1, method, final_url = generate_image(en_text)
                if image1:
                    st.image(image1, caption=f"Level 1 Image via {method}", width="stretch")
                  #  if final_url:
                     #   st.caption(f"Source: {final_url}")
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 1: EVALUATION ----
            st.markdown('<div class="result-card" id="l1-eval">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l1">Level 1</span> Evaluation</h3>', unsafe_allow_html=True)
            with st.spinner("Five-factor analysis (original)..."):
                orig_eval = evaluate_factors(en_text)
            st.code(orig_eval)
            orig_avg = calculate_average_score(orig_eval)
            st.code('As this prompt average is lower than 8, so it is categorized as a LEVEL 1 prompt')
            st.code('Now, system will enhance it to reach Level 2.')
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- First Improvement to Level 2 candidate ----
            with st.spinner("Enhancing your prompt... / æ­£åœ¨ä¼˜åŒ–æç¤ºè¯..."):
                improved = improve_text(en_text)

            # ---- Level 2 Candidate: PROMPT ----
            st.markdown('<div class="result-card" id="l2-prompt">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Improving to Level 2</span> Prompt</h3>', unsafe_allow_html=True)
            st.write(improved)
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 2 Candidate: IMAGE ----
            st.markdown('<div class="result-card" id="l2-image">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Improving to Level 2</span> Image</h3>', unsafe_allow_html=True)
            with st.spinner("Generating improved... / æ­£åœ¨ç”Ÿæˆä¼˜åŒ–åŽçš„å›¾åƒ..."):
                # IMPORTANT FIX: use **improved** only (not en_text+improved)
                latest_image, method, final_url = generate_image(improved)
                if latest_image:
                    st.image(latest_image, caption=f"Image (Improved) via {method}", width="stretch")
                   # if final_url:
                    #    st.caption(f"Source: {final_url}")
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Level 2 Candidate: EVALUATION ----
            st.markdown('<div class="result-card" id="l2-eval">', unsafe_allow_html=True)
            st.markdown('<h3 class="section-heading"><span class="chip chip-l2">Improving to Level 2</span> Evaluation</h3>', unsafe_allow_html=True)
            with st.spinner("Five-factor analysis (improved)..."):
                improved_eval = evaluate_factors(improved)
            st.code(improved_eval)
            avg_score = calculate_average_score(improved_eval)
            if avg_score < 8.0:
                st.code('As this prompt average is lower than 8, so it is categorized as a LEVEL 1 prompt')
                st.code('Now, system will again enhance it to reach Level 2.')
            else:
                st.code('As this prompt average is higher than 8, so it is categorized as a LEVEL 2 prompt')
            st.markdown('</div>', unsafe_allow_html=True)

            # ---- Repeat improvements until >= 8 ----
            attempts = 0
            max_rounds = 3
            while avg_score < 8.0 and attempts < max_rounds:
                attempts += 1
                st.markdown(f'<div class="result-card" id="l2-attempt-{attempts}">', unsafe_allow_html=True)
                st.markdown(
                    f'<h3 class="section-heading"><span class="chip chip-l2">Level 2</span>'
                    f'<span class="chip chip-attempt">Improvement Attempt {attempts}</span></h3>',
                    unsafe_allow_html=True
                )
                st.markdown(f'<div class="small">Previous average: {avg_score:.2f} &nbsp;â€“&nbsp; Improving again...</div>', unsafe_allow_html=True)

                improved = improve_text(improved)

                st.markdown('<div class="subheading">Prompt</div>', unsafe_allow_html=True)
                st.write(improved)

                st.markdown('<div class="subheading">Image</div>', unsafe_allow_html=True)
                with st.spinner("Generating image (updated prompt)..."):
                    latest_image, method, final_url = generate_image(improved)
                    if latest_image:
                        st.image(latest_image, caption=f"Level 2 Image â€¢ Updated Attempt {attempts} via {method}", width="stretch")
                      #  if final_url:
                       #     st.caption(f"Source: {final_url}")

                st.markdown('<div class="subheading">Evaluation</div>', unsafe_allow_html=True)
                with st.spinner("Five-factor analysis (updated)..."):
                    improved_eval = evaluate_factors(improved)
                st.code(improved_eval)
                avg_score = calculate_average_score(improved_eval)

                st.markdown(f'<div class="small">New average: <b>{avg_score:.2f}</b></div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)  # close attempt card

            if avg_score >= 8.0:
                st.success(f"Final average: {avg_score:.2f} âœ…")
            else:
                st.info(f"Best average after {attempts} attempt(s): {avg_score:.2f}")

            url2 = upload_image_and_get_url(st.session_state.username, latest_image) if latest_image is not None else None
            append_history(st.session_state.username, en_text, improved, timestamp, url2, improved_eval)

        # Close wrapper after all content is added
        wrapper_close.markdown('</div>', unsafe_allow_html=True)
        # Back to top helper
        st.markdown('<div class="small">â†‘ <a href="#top">Back to top</a></div>', unsafe_allow_html=True)
