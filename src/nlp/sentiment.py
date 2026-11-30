"""Hybrid multilingual sentiment engine (Cantonese/TC, Korean, English).

Combines:
1. Domain-tuned HKEX (Cantonese/Traditional Chinese), KRX (Korean), and English
   financial sentiment lexicons + engagement/emoji/negation calibration.
2. Optional HuggingFace multilingual transformer (`twitter-xlm-roberta-base-sentiment`).
3. Optional LLM refinement (`OPENAI_API_KEY` or `GEMINI_API_KEY`) when enabled.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Dict, List, Optional, Tuple

import httpx

from src.config import Settings
from src.schemas import NewsArticle, SocialPost

logger = logging.getLogger(__name__)

# Weighted multilingual financial lexicons: term -> polarity in [-1.0, +1.0]
POSITIVE_TERMS: Dict[str, float] = {
    # English financial
    "beat": 0.65, "beats": 0.65, "upgrade": 0.75, "upgraded": 0.75, "outperform": 0.70,
    "bullish": 0.80, "rally": 0.70, "breakout": 0.75, "expansion": 0.55, "upbeat": 0.65,
    "surge": 0.75, "strong": 0.55, "buy": 0.60, "accumulate": 0.55, "upside": 0.60,
    "growth": 0.50, "profit": 0.55, "rebound": 0.60, "record": 0.50, "moon": 0.70,
    # Traditional Chinese / Cantonese (HKEX / LIHKG / AAStocks)
    "爆升": 0.90, "大升": 0.80, "看好": 0.75, "利好": 0.75, "加倉": 0.70,
    "長揸": 0.60, "北水": 0.45, "狂買": 0.80, "突破": 0.70, "勝預期": 0.85,
    "上調": 0.75, "目標價": 0.30, "開車": 0.65, "反彈": 0.65, "強勁": 0.70,
    "偏低": 0.40, "低估": 0.65, "買入": 0.65, "掃貨": 0.75, "發力": 0.65,
    "飆升": 0.85, "創新高": 0.85, "增持": 0.65, "回購": 0.55, "賺錢": 0.60,
    # Korean (KRX / Naver Finance / Daum Finance)
    "떡상": 0.90, "가즈아": 0.85, "매수": 0.65, "강력 매수": 0.90, "쌍끌이": 0.80,
    "상향": 0.75, "서프라이즈": 0.85, "반등": 0.65, "돌파": 0.75, "불장": 0.85,
    "호재": 0.75, "기대감": 0.55, "신고가": 0.85, "급등": 0.85, "상승": 0.65,
    "저평가": 0.60, "수주": 0.65, "흑자": 0.70, "실적 개선": 0.75, "외국인 순매수": 0.80,
    # Emojis
    "🚀": 0.85, "📈": 0.70, "🔥": 0.55, "💎": 0.55,
}

NEGATIVE_TERMS: Dict[str, float] = {
    # English financial
    "miss": -0.65, "missed": -0.65, "downgrade": -0.75, "underperform": -0.70,
    "bearish": -0.80, "plunge": -0.85, "headwinds": -0.60, "cautious": -0.45,
    "weak": -0.60, "sell": -0.55, "selloff": -0.75, "decline": -0.60, "loss": -0.65,
    "slump": -0.75, "warning": -0.65, "risk": -0.35, "drop": -0.55, "crash": -0.90,
    # Traditional Chinese / Cantonese (HKEX / LIHKG / AAStocks)
    "止蝕": -0.70, "蟹貨": -0.65, "插水": -0.85, "睇淡": -0.75, "利淡": -0.75,
    "大跌": -0.85, "仲跌緊": -0.70, "穿底": -0.80, "出貨": -0.65, "走資": -0.75,
    "減持": -0.65, "偏弱": -0.60, "回調": -0.50, "爆煲": -0.90, "沽空": -0.70,
    "套牢": -0.65, "割肉": -0.75, "跌穿": -0.75, "差過預期": -0.85, "疲弱": -0.65,
    # Korean (KRX / Naver Finance / Daum Finance)
    "떡락": -0.90, "물렸다": -0.75, "손절": -0.75, "공매도": -0.60, "하락": -0.65,
    "둔화": -0.60, "악재": -0.80, "폭락": -0.90, "급락": -0.85, "개미털기": -0.55,
    "매도": -0.60, "부진": -0.65, "적자": -0.75, "어닝쇼크": -0.90, "하향": -0.75,
    "고점": -0.40, "위험": -0.50, "붕괴": -0.90, "실망": -0.65,
    # Emojis
    "📉": -0.75, "💀": -0.70, "😭": -0.55, "🔻": -0.70,
}

NEGATIONS = ("not", "never", "no ", "唔", "無", "不是", "沒有", "안", "못", "아니")


class HybridSentimentAnalyzer:
    """Scores multilingual social posts and news articles into [-1.0, +1.0]."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._transformer_pipeline = None
        if settings.enable_transformer_nlp:
            self._init_transformer()

    def _init_transformer(self) -> None:
        try:
            from transformers import pipeline

            self._transformer_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                truncation=True,
                max_length=256,
            )
            logger.info("Loaded multilingual XLM-RoBERTa sentiment model.")
        except Exception as exc:
            logger.warning("Transformer NLP unavailable (%s); falling back to multilingual lexicon.", exc)
            self._transformer_pipeline = None

    def score_lexicon(self, text: str) -> Tuple[float, float]:
        """Compute lexicon-based sentiment in [-1, 1] and confidence in [0.25, 1.0]."""
        if not text:
            return 0.0, 0.25

        lowered = text.lower()
        hits: List[float] = []

        for term, weight in POSITIVE_TERMS.items():
            idx = lowered.find(term.lower())
            if idx != -1:
                window = lowered[max(0, idx - 8) : idx]
                flipped = -weight * 0.7 if any(neg in window for neg in NEGATIONS) else weight
                hits.append(flipped)

        for term, weight in NEGATIVE_TERMS.items():
            idx = lowered.find(term.lower())
            if idx != -1:
                window = lowered[max(0, idx - 8) : idx]
                flipped = -weight * 0.5 if any(neg in window for neg in NEGATIONS) else weight
                hits.append(flipped)

        if not hits:
            return 0.0, 0.30

        raw_sum = sum(hits)
        score = math.tanh(raw_sum / 1.4)
        confidence = min(0.95, 0.45 + 0.15 * len(hits))
        return round(float(score), 4), round(float(confidence), 4)

    def _score_transformer(self, text: str) -> Optional[Tuple[float, float]]:
        if self._transformer_pipeline is None:
            return None
        try:
            out = self._transformer_pipeline(text[:512])[0]
            label = str(out.get("label", "")).lower()
            prob = float(out.get("score", 0.5))
            if "pos" in label or "2" in label:
                return prob, prob
            if "neg" in label or "0" in label:
                return -prob, prob
            return 0.0, prob
        except Exception:
            return None

    def _score_llm_batch(self, texts: List[str]) -> Optional[List[float]]:
        """Optional Gemini/OpenAI batch sentiment refinement when key & flag are enabled."""
        if not self.settings.enable_llm_enrichment or not texts:
            return None
        prompt = (
            "Score each financial social/news snippet on a [-1.0, 1.0] scale where -1 is very bearish "
            "and +1 is very bullish. Return ONLY a JSON array of floats.\n\n"
            + json.dumps(texts[:20], ensure_ascii=False)
        )
        try:
            if self.settings.gemini_api_key:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={self.settings.gemini_api_key}"
                )
                resp = httpx.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=20.0,
                )
                resp.raise_for_status()
                raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                if match:
                    vals = json.loads(match.group(0))
                    if len(vals) == len(texts[:20]):
                        return [float(max(-1.0, min(1.0, v))) for v in vals]
            elif self.settings.openai_api_key:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                    },
                    timeout=20.0,
                )
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"]
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                if match:
                    vals = json.loads(match.group(0))
                    if len(vals) == len(texts[:20]):
                        return [float(max(-1.0, min(1.0, v))) for v in vals]
        except Exception as exc:
            logger.warning("Optional LLM sentiment batch skipped: %s", exc)
        return None

    def score_text(self, text: str, likes: int = 0, dislikes: int = 0) -> Tuple[float, float, str]:
        """Score text combining lexicon, optional transformer, and community reaction balance."""
        lex_score, lex_conf = self.score_lexicon(text)
        method = "lexicon"

        score = lex_score
        conf = lex_conf

        tr_res = self._score_transformer(text)
        if tr_res is not None:
            tr_score, tr_conf = tr_res
            score = 0.55 * tr_score + 0.45 * lex_score
            conf = 0.55 * tr_conf + 0.45 * lex_conf
            method = "hybrid_xlm_roberta_lexicon"

        # Subtle crowd validation nudge from upvote/downvote ratio
        if likes + dislikes >= 5:
            reaction_balance = (likes - dislikes) / (likes + dislikes + 2.0)
            score = max(-1.0, min(1.0, 0.85 * score + 0.15 * reaction_balance))

        return round(score, 4), round(conf, 4), method

    def annotate_posts(self, posts: List[SocialPost]) -> List[SocialPost]:
        """Populate sentiment_score, sentiment_confidence, and sentiment_method on posts."""
        for post in posts:
            s, c, m = self.score_text(post.text, likes=post.likes, dislikes=post.dislikes)
            post.sentiment_score = s
            post.sentiment_confidence = c
            post.sentiment_method = m

        # Optional LLM polish on top-engagement posts
        if self.settings.enable_llm_enrichment and posts:
            top_indices = sorted(
                range(len(posts)),
                key=lambda i: posts[i].likes + posts[i].views,
                reverse=True,
            )[:20]
            llm_scores = self._score_llm_batch([posts[i].text for i in top_indices])
            if llm_scores:
                for idx, llm_s in zip(top_indices, llm_scores):
                    posts[idx].sentiment_score = round(0.5 * posts[idx].sentiment_score + 0.5 * llm_s, 4)
                    posts[idx].sentiment_method += "+llm"

        return posts

    def annotate_news(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        """Populate sentiment_score and sentiment_confidence on Exa news articles."""
        for art in articles:
            combined = f"{art.title}. {' '.join(art.highlights)} {art.text[:400]}".strip()
            s, c, _ = self.score_text(combined)
            art.sentiment_score = s
            art.sentiment_confidence = c
        return articles
