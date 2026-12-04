
import os
from openai import OpenAI

VALID_CLASSES = {
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash"
}


def explain_disposal(material, confidence):
    material = str(material).lower().strip()

    if material not in VALID_CLASSES:
        raise ValueError("Unsupported material class")

    confidence = float(confidence)

    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1")

    if not os.getenv("OPENAI_API_KEY"):
        return "AI guidance is unavailable. Please try again later."

    try:
        client = OpenAI()

        response = client.responses.create(
            model="gpt-4.1-mini",
            instructions=(
                "You are SortSmart's household waste assistant. "
                "Give 2-3 short disposal or preparation tips based "
                "only on the predicted material and confidence. "
                "Do not invent local recycling rules. "
                "Do not provide hazardous waste handling advice. "
                "If confidence is below 60%, explain that the "
                "classification is uncertain. "
                "Always remind the user to check local municipal rules."
            ),
            input=(
                f"Predicted material: {material}\n"
                f"Confidence: {confidence:.1%}"
            ),
            max_output_tokens=180
        )

        return response.output_text or "No guidance was generated."

    except Exception as error:
        print(f"OpenAI request failed: {type(error).__name__}")
        return "AI guidance is temporarily unavailable."
