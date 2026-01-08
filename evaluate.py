
from transformers import pipeline
import evaluate

translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-ar")
bleu = evaluate.load("bleu")
text = "I will graduate next month."
expected_translation = "سأتخرج الشهر القادم" 


translation = translator(text)
translated_text = translation[0]['translation_text']

print(translation[0]['translation_text'])
with open("output.txt", "w", encoding="utf-8") as f:
    f.write(translation[0]['translation_text'])
  
predictions = [translated_text]
references = [[expected_translation]]  

bleu_score = bleu.compute(predictions=predictions, references=references)
print(f"Model Translation: {translated_text}")
print(f"Expected Translation: {expected_translation}")
print(f"BLEU Score: {bleu_score['bleu'] * 100:.2f}%")