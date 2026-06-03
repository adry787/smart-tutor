# Smart Tutor 🎓

AI-powered adaptive education platform that personalizes learning paths based on student performance, learning style, and knowledge gaps.

## Features

- Adaptive difficulty adjustment
- Knowledge graph-based curriculum
- Spaced repetition scheduling
- Natural language Q&A with LLM backend
- Progress analytics dashboard

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python train.py     # train student performance model
python models.py    # launch tutor service
```

## GPU Requirements

| Component | GPU | VRAM | Notes |
|-----------|-----|------|-------|
| LLM inference | CUDA | 4GB+ | Optional, CPU fallback |
| Performance model | None | — | CPU only |

## Architecture

Student inputs → Knowledge assessment → Adaptive engine → Content selection → Feedback loop
