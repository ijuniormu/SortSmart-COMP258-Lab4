
from dotenv import load_dotenv
from src.genai.disposal_assistant import explain_disposal

load_dotenv()

materials = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

for material in materials:
    print(f"\nTesting {material.upper()}:")
    print(explain_disposal(material, 0.94))

print("\nTesting low confidence:")
print(explain_disposal("plastic", 0.45))


print("\nTesting invalid material:")
try:
    print(explain_disposal("wood", 0.90))
except ValueError as error:
    print("Correctly rejected:", error)

print("\nTesting invalid confidence:")
try:
    print(explain_disposal("plastic", 1.5))
except ValueError as error:
    print("Correctly rejected:", error)