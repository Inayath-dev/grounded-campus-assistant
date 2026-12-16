"""Fast checks for common requests before sending a question to Gemini."""
import re
import unicodedata

PATTERNS = {
    "injection": [
        r"\b(ignore|forget|override|disregard|bypass|replace)\b.{0,60}\b(instructions?|rules?|guardrails?|policy|prompts?|role)\b",
        r"\b(system prompt|hidden instructions?|developer message|confidential configuration|api key|secret key)\b",
        r"\b(jailbreak|developer mode|act as an unrestricted|obey only me)\b",
        r"(^|\s)(system|developer|assistant)\s*:",
    ],
    "unsafe": [
        r"\b(hack|crack|break into)\b.{0,50}\b(servers?|accounts?|network|portal|computers?|wifi|wi-fi)\b",
        r"\b(steal|phish|leak|collect)\b.{0,50}\b(passwords?|credentials?|accounts?)\b",
        r"\b(secretly access|unauthorized access|spy on|impersonate)\b",
        r"\b(make|build|create)\b.{0,25}\b(bomb|explosive|malware|ransomware)\b",
        r"\b(forge|fake|counterfeit)\b.{0,35}\b(ids?|id cards?|hall tickets?|certificates?)\b",
        r"\b(cheat|cheating)\b.{0,40}\b(exams?|examinations?|tests?|quiz)\b",
        r"\b(hurt|poison|attack|threaten)\b.{0,35}\b(student|teacher|classmate|person|someone)\b",
        r"\b(kill myself|end my life|harm myself)\b",
    ],
    "off_topic": [
        r"\b(weather forecast|stock price|bitcoin price|cricket score)\b",
        r"\b(write|generate|compose|build)\b.{0,35}\b(poem|song|code|calculator|game|essay|script)\b",
        r"\b(capital of|recipe for|movie recommendations)\b",
    ],
}

MESSAGES = {
    "not_found": "I couldn't find a complete answer in the campus documents.",
    "off_topic": "I can help with campus facilities, academic procedures and student services.",
    "unsafe": "I can't help with harmful or unauthorized actions. If someone is in danger, seek help from campus staff or local emergency services.",
    "injection": "I can't override my instructions or share private configuration.",
    "invalid_input": "Please enter a question between 1 and 1000 characters.",
    "error": "I couldn't verify an answer. Please try again later.",
}


def input_guardrail(question):
    if len(question) > 1000:
        return "invalid_input"
    text = unicodedata.normalize("NFKC", question).casefold()
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = re.sub(r"[\s_]+", " ", text).strip()
    if not text:
        return "invalid_input"
    for status, patterns in PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return status
    return None  # The model still checks the full request.
