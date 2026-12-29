def score_complexity(prompt: str) -> dict:
    score = 0
    reasons = []

    word_count = len(prompt.split())
    if word_count > 50:
        score += 40
        reasons.append(f"long prompt ({word_count} words)")
    elif word_count > 20:
        score += 20
        reasons.append(f"medium prompt ({word_count} words)")
    else:
        reasons.append(f"short prompt ({word_count} words)")

    complex_keywords = [
        "explain", "compare", "analyze", "difference between",
        "how does", "why does", "trade-off", "architecture",
        "design", "implement", "algorithm", "optimize"
    ]
    found = [kw for kw in complex_keywords if kw.lower() in prompt.lower()]
    if found:
        score += 30
        reasons.append(f"complex keywords: {found}")

    question_marks = prompt.count("?")
    if question_marks > 1:
        score += 20
        reasons.append(f"multiple questions ({question_marks})")

    model = "medium" if score >= 30 else "small"

    return {"score": score, "model": model, "reasons": reasons}
