import os
import PyPDF2
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Función para extraer texto de PDF con manejo de errores
def extract_text_from_pdf(pdf_path):
    text = ''
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + '\n'
    except Exception as e:
        text = f'Error leyendo PDF: {e}'
    return text

# Clase para consultas simples
class TextQuerySystem:
    def __init__(self, documents):
        self.documents = documents
        # Usar un modelo ligero para evitar problemas de memoria
        self.tokenizer = AutoTokenizer.from_pretrained('distilgpt2')
        self.model = AutoModelForCausalLM.from_pretrained('distilgpt2')

    def query(self, question):
        # Concatenar documentos
        context = '\n'.join(self.documents.values())
        input_text = f"Context: {context}\nQuestion: {question}\nAnswer:"
        inputs = self.tokenizer.encode(input_text, return_tensors='pt')
        outputs = self.model.generate(inputs, max_length=200, num_return_sequences=1)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer


if __name__ == '__main__':
    docs = {}
    pdf_path = os.path.join(os.path.dirname(__file__), 'example.pdf')
    if os.path.exists(pdf_path):
        docs['example.pdf'] = extract_text_from_pdf(pdf_path)
    else:
        docs['example.pdf'] = 'PDF de ejemplo no encontrado.'

    docs['info.txt'] = 'Million Luxury es una empresa líder en bienes raíces en Miami.'

    system = TextQuerySystem(docs)

    question = '¿Dónde está ubicado el proyecto?'
    answer = system.query(question)
    print('Respuesta del sistema:')
    print(answer)