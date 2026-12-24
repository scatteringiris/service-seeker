"""Local 0ms hold-announcement loop detection and utterance triage."""

import re
from collections import Counter, deque
from typing import Literal

import numpy as np

_TOKEN_RE = re.compile(r"\b\w+\b")

HOLD_ANNOUNCEMENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\byour call is important to us\b",
        r"\bplease continue to hold\b",
        r"\bplease hold while we (?:connect|transfer) you\b",
        r"\bthank you for holding\b",
        r"\bthank you for your patience\b",
        (
            r"\ball of our (?:agents|representatives|operators|specialists) "
            r"are (?:currently )?(?:busy|assisting)\b"
        ),
        (
            r"\bnext available (?:[a-z]+\s+){0,3}"
            r"(?:agent|representative|operator|specialist|technician|consultant)\b"
        ),
        r"\bestimated wait time\b",
        r"\byou are (?:currently )?(?:number |#)\d+ in (?:the )?queue\b",
        r"\bplease stay on the line\b",
        r"\bwe appreciate your patience\b",
        r"\bhigh(?:er)?(?: than (?:normal|usual))? (?:call|chat|contact) volume\b",
        r"\byour chat is important to us\b",
        r"\bthank you for waiting\b",
        (
            r"\b(?:connecting|transferring) you to (?:an? |the )?(?:live )?"
            r"(?:[a-z]+\s+){0,2}(?:agent|representative|specialist|advisor)\b"
        ),
        (
            r"\bfinding (?:an? |the )?(?:available )?"
            r"(?:[a-z]+\s+){0,2}(?:agent|representative|specialist|advisor)\b"
        ),
        (
            r"\ban? (?:live )?(?:[a-z]+\s+){0,2}(?:agent|representative|specialist|advisor) "
            r"will be with you (?:shortly|soon|momentarily)\b"
        ),
        r"\bplease wait while we (?:connect|transfer) you\b",
        (
            r"\b(?:calls? (?:to and from [a-z\s]{1,40} )?(?:may be|are)|"
            r"this call (?:may be|is)) (?:monitored|recorded)\b"
        ),
        r"\b(?:in accordance with|under|refer to|review) our privacy policy\b",
        r"\bpersonal information you provide (?:to us )?will be collected\b",
        r"\b(?:our )?phone lines (?:may get|are currently) busy\b",
    )
)

HUMAN_PICKUP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        (
            r"\b(?:hi|hello|welcome|thanks|good morning|good afternoon|good evening)[^.,;]{0,40}[.,;]?\s*"
            r"(?:thanks for waiting,?\s*)?(?:this is|my name is) [a-z]+\b"
        ),
        (
            r"\b(?:hi|hello|hey|good morning|good afternoon|good evening)"
            r"(?:,? [a-z]+)?,?\s+(?:thanks for (?:waiting|holding),?\s+)?"
            r"it'?s (?!(?:a|an|the|not|just|very|really|so|still|currently|always|"
            r"great|good|quick|easy|free|time|busy|important)\b)[a-z]+ "
            r"(?:here|calling|from)\b"
        ),
        r"\b(?:hi|hello|hey) again\b",
        r"\bhow can i (?:help|assist)(?: you)?(?: today)?\b",
        r"\bhow may i (?:help|assist)(?: you)?(?: today)?\b",
        r"\b(?:am i audible|can you hear me)\b",
        r"\bis there anything else i can (?:help|assist)(?: you)? with\b",
        r"\bi(?:'ve| have) (?:checked|found|booked|scheduled|looked up)\b",
        r"\bspeaking,? how can i help\b",
        r"\byou(?:'re| are) speaking with [a-z]+\b",
        (
            r"(?:^|[.,!?]\s+)"
            r"(?!(?:when|before|after|while|if|by|for|of|to|are|is|was|were|be|been|"
            r"not|stop|keep|start|still|currently|already|now|just)\b)[a-z]+ speaking\b"
        ),
        r"\bwho am i speaking with\b",
        r"\b(?:can|may) i (?:start by getting|get) your (?:name|account|reference)\b",
    )
)

_KEYPAD_VERB = r"(?:press|dial|select|choose|hit)(?:\s+or\s+say)?"
_KEYPAD_TOKEN = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|star|pound|hash)"

IVR_MENU_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b(?:please\s+)?{_KEYPAD_VERB}\s+{_KEYPAD_TOKEN}\s+(?:for|to)\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:for|to|if you) [^.,;]{{1,70}},?\s*(?:please\s+)?{_KEYPAD_VERB}\s+{_KEYPAD_TOKEN}\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:please\s+)?{_KEYPAD_VERB}\s+{_KEYPAD_TOKEN}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:enter|key\s+in|type|input|punch\s+in)\s+(?:your\s+)?(?:[a-z0-9-]+\s+){0,5}?"
        r"(?:number|digits?|pin|postcode|zip|date\s+of\s+birth|dob|code|id|extension)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bfollowed\s+by\s+(?:the\s+)?(?:hash|pound|star|[#*])\b", re.IGNORECASE),
    re.compile(r"\busing\s+(?:your\s+)?(?:telephone\s+)?keypad\b", re.IGNORECASE),
)

MID_CALL_HOLD_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:please )?hold (?:on(?: the line)?|for (?:just )?a (?:moment|second|minute))\b",
        r"\b(?:put|place) you on hold\b",
        r"\bwhile i (?:check|look up)\b",
    )
)


_DIRECT_QUESTION_GUARD_RE = re.compile(
    r"\b(?:can|could|may|would|do|did|will) (?:i|you) "
    r"(?:confirm|check|get|give|provide|verify|tell|share|have|grab)\b",
    re.IGNORECASE,
)


def is_mid_call_hold_request(text: str) -> bool:
    """Return True if a live human utterance is asking the caller to hold mid-call."""
    if _DIRECT_QUESTION_GUARD_RE.search(text):
        return False
    return any(p.search(text) for p in MID_CALL_HOLD_REQUEST_PATTERNS)


WEBCHAT_INACTIVITY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bare you still there\b",
        r"\bstill (?:there|with us|need help|need assistance)\b",
        r"\bchat (?:will|is about to) (?:close|end|time ?out)\b",
        r"\brespond (?:within|in) \d+ (?:second|minute)s?\b",
        r"\b(?:tap|click|reply) (?:to )?(?:stay|keep)\b",
    )
)


def is_inactivity_prompt(text: str) -> bool:
    """Return True if a webchat system prompt is checking whether the user is still present."""
    return any(p.search(text) for p in WEBCHAT_INACTIVITY_PATTERNS)


_HUMAN_CHECKIN_PATTERN = re.compile(
    r"\b(?:hello\b|are you there|can you hear me|anybody there|anyone there)\b",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class TfidfLoopDetector:
    """Sliding-window TF-IDF cosine similarity detector for repeating hold announcements."""

    def __init__(
        self,
        *,
        window_size: int = 20,
        similarity_threshold: float = 0.82,
        consecutive_threshold: int = 3,
        consecutive_similarity_threshold: float = 0.70,
        min_tokens: int = 3,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.window_size = window_size
        self.similarity_threshold = similarity_threshold
        self.consecutive_threshold = consecutive_threshold
        self.consecutive_similarity_threshold = consecutive_similarity_threshold
        self.min_tokens = min_tokens
        self._window: deque[Counter[str]] = deque(maxlen=window_size)
        self._consecutive_hits: int = 0

    @property
    def window_count(self) -> int:
        """Return the number of utterances currently retained in the sliding window."""
        return len(self._window)

    def reset(self) -> None:
        """Clear the sliding window and consecutive match counter."""
        self._window.clear()
        self._consecutive_hits = 0

    def _max_similarity_against_window(self, tokens: list[str]) -> float:
        if len(tokens) < self.min_tokens or not self._window:
            return 0.0

        candidate_counts = Counter(tokens)
        docs = [*self._window, candidate_counts]
        vocab: dict[str, int] = {}
        for doc in docs:
            for term in doc:
                if term not in vocab:
                    vocab[term] = len(vocab)

        n_docs = len(docs)
        n_terms = len(vocab)
        if n_terms == 0:
            return 0.0

        tf_matrix = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, doc in enumerate(docs):
            total = sum(doc.values())
            if total == 0:
                continue
            for term, count in doc.items():
                tf_matrix[row_idx, vocab[term]] = count / total

        df = np.count_nonzero(tf_matrix > 0, axis=0)
        idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        tfidf = tf_matrix * idf

        norms = np.linalg.norm(tfidf, axis=1)
        candidate_norm = norms[-1]
        if candidate_norm == 0.0:
            return 0.0

        prior_vectors = tfidf[:-1]
        prior_norms = norms[:-1]
        valid = prior_norms > 0.0
        if not np.any(valid):
            return 0.0

        dots = prior_vectors[valid] @ tfidf[-1]
        sims = dots / (prior_norms[valid] * candidate_norm)
        return float(np.clip(np.max(sims), 0.0, 1.0))

    def check_similarity(self, text: str) -> float:
        """Compute maximum cosine similarity against the window without mutating state."""
        tokens = _tokenize(text)
        return self._max_similarity_against_window(tokens)

    def add_and_check(self, text: str) -> tuple[bool, float]:
        """Add an utterance if >= min_tokens and return (is_loop, max_cosine_similarity)."""
        tokens = _tokenize(text)
        if len(tokens) < self.min_tokens:
            self._consecutive_hits = 0
            return False, 0.0

        max_sim = self._max_similarity_against_window(tokens)
        self._window.append(Counter(tokens))

        if max_sim >= self.consecutive_similarity_threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        is_loop = (
            max_sim >= self.similarity_threshold
            or self._consecutive_hits >= self.consecutive_threshold
        )
        return is_loop, max_sim


_MID_CALL_RETURN_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bthank(?:s| you) for holding\b",
        r"\bthank(?:s| you) for waiting\b",
        r"\bthank(?:s| you) for your patience\b",
    )
)


_VIRTUAL_BOT_INTRO_RE = re.compile(
    r"\b(?:virtual\s+(?:assistant|concierge|agent)|automated\s+(?:assistant|chat|messaging)|chatbot)\b",
    re.IGNORECASE,
)


def classify_hold_utterance_heuristic(
    text: str,
    loop_detector: TfidfLoopDetector | None = None,
    *,
    mid_call_hold: bool = False,
) -> Literal["hold_announcement", "human_agent", "ivr_menu", "ambiguous"]:
    """Perform fast 0ms local triage on a remote utterance during IVR or hold wait."""
    stripped = text.strip()
    if not stripped:
        return "ambiguous"

    if _VIRTUAL_BOT_INTRO_RE.search(stripped):
        return "ivr_menu"

    matched_hold_patterns = [p for p in HOLD_ANNOUNCEMENT_PATTERNS if p.search(stripped)]
    matches_hold = bool(matched_hold_patterns)
    matches_human = any(p.search(stripped) for p in HUMAN_PICKUP_PATTERNS)

    # During a mid-call hold, a returning human often opens with
    # "Thanks for your patience, so that's $79 a month" — let the LLM
    # classifier decide instead of auto-dropping it as a hold loop.
    if (
        mid_call_hold
        and matches_hold
        and not matches_human
        and any(p.search(stripped) for p in _MID_CALL_RETURN_PATTERNS)
        and all(
            any(tok in p.pattern for tok in ("holding", "waiting", "patience"))
            for p in matched_hold_patterns
        )
    ):
        return "ambiguous"

    if matches_hold and not matches_human:
        if loop_detector is not None:
            loop_detector.add_and_check(stripped)
        return "hold_announcement"

    if matches_human and not matches_hold:
        return "human_agent"

    if loop_detector is not None and not _HUMAN_CHECKIN_PATTERN.search(stripped):
        is_loop, _ = loop_detector.add_and_check(stripped)
        if is_loop:
            return "hold_announcement"

    if any(p.search(stripped) for p in IVR_MENU_PATTERNS):
        return "ivr_menu"

    return "ambiguous"
