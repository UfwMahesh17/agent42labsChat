import os
import logging
import random
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from langchain.vectorstores import Chroma
from langchain.embeddings import CohereEmbeddings
from langchain.llms import Cohere
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
import PyPDF2
from docx import Document as DocxDocument
from transformers import BlenderbotTokenizer, BlenderbotForConditionalGeneration
import io

# --- Config ---
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "xwPJaIwfxeLaMvow4oVypOUvWjsNAFWUzosSd4Tq")
UPLOAD_FOLDER = 'uploaded_files'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
CONTACT_INFO = "You can reach us at support@agent42labs.com or call +91 7027119799."

# --- Logging ---
logging.basicConfig(filename='chatbot.log', level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

# --- Flask App ---
app = Flask(__name__)
CORS(app)

# --- LangChain Setup ---
embeddings = CohereEmbeddings(cohere_api_key=COHERE_API_KEY)
llm = Cohere(cohere_api_key=COHERE_API_KEY)
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant for our company. Answer ONLY using the provided context. 
Summarize and organize your answer clearly, avoid repetition, and be friendly.
If the answer is not in the context, do NOT make up information.

Context:
{context}

Question:
{question}

Answer:
"""
)

qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    memory=memory,
    combine_docs_chain_kwargs={"prompt": prompt_template}
)

# --- BlenderBot Fallback Setup ---
blenderbot_tokenizer = BlenderbotTokenizer.from_pretrained("facebook/blenderbot-400M-distill")
blenderbot_model = BlenderbotForConditionalGeneration.from_pretrained("facebook/blenderbot-400M-distill")

fallback_variations = [
    "I'm not sure about that, but I'm here to help with anything else you need!",
    "That's an interesting question! Could you tell me more or ask about something else?",
    "Let's talk about something else! What else would you like to know?",
    "I may not have that info, but I can help with other topics or questions.",
    "I'm always learning! Feel free to ask about our company, products, or anything else."
]

def get_fallback_response(user_question, fail_count):
    if fail_count >= 2:
        return f"{random.choice(fallback_variations)}\n\n{CONTACT_INFO}"
    system_prompt = (
        "You are a friendly, helpful chatbot. "
        "If you don't know the answer, just have a friendly conversation or ask the user to clarify. "
        "User: "
    )
    full_input = system_prompt + user_question
    inputs = blenderbot_tokenizer([full_input], return_tensors="pt")
    reply_ids = blenderbot_model.generate(**inputs, max_new_tokens=60)
    response = blenderbot_tokenizer.batch_decode(reply_ids, skip_special_tokens=True)[0]
    if any(phrase in response.lower() for phrase in ["sorry", "i don't know", "no information", "not sure"]):
        return random.choice(fallback_variations)
    return response

def extract_text_from_file(filepath):
    ext = filepath.rsplit('.', 1)[-1].lower()
    try:
        if ext == 'txt':
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        elif ext == 'pdf':
            text = ""
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        elif ext == 'docx':
            doc = DocxDocument(filepath)
            return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        logging.error(f"Error extracting text from {filepath}: {e}")
    return ""

# --- Multi-file Upload Endpoint ---
@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        files = request.files.getlist('files')
        if not files:
            return jsonify({'error': 'No files uploaded'}), 400
        for file in files:
            filename = file.filename
            if not filename:
                continue
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            text = extract_text_from_file(filepath)
            if text and text.strip():
                vectorstore.add_texts([text], metadatas=[{"source": filename}])
        return jsonify({'message': 'Files uploaded and indexed successfully.'})
    except Exception as e:
        logging.error(f"Upload error: {e}")
        return jsonify({'error': 'Internal server error'}), 500

# --- Chat Endpoint with Memory and Fallback ---
@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        question = data.get('question', '').strip()
        history = data.get('history', [])  # List of previous messages (optional)
        fail_count = data.get('fail_count', 0)
        if not question:
            return jsonify({'error': 'No question provided'}), 400

        # Use chat history for context
        memory.chat_memory.messages = []
        for msg in history:
            if msg['role'] == 'user':
                memory.chat_memory.add_user_message(msg['content'])
            else:
                memory.chat_memory.add_ai_message(msg['content'])

        result = qa_chain({"question": question})
        answer = result["answer"].strip()

        # Fallback if answer is empty or generic
        if not answer or "i don't know" in answer.lower() or "sorry" in answer.lower():
            answer = get_fallback_response(question, fail_count)
            fail_count += 1
        else:
            fail_count = 0  # Reset fail count on success
        logging.info(f"Q: {question} | A: {answer}")
        return jsonify({'answer': answer, 'fail_count': fail_count})

    except Exception as e:
        logging.error(f"Chat error: {e}")
        return jsonify({'answer': f'Chatbot encountered an error: {e}'}), 500

# --- Export Endpoint ---
@app.route('/export', methods=['POST'])
def export():
    try:
        data = request.json
        export_type = data.get('type', 'txt')  # pdf, docx, txt, json
        content = data.get('content', '')
        filename = data.get('filename', 'chat_export')

        if export_type == 'txt':
            return send_file(io.BytesIO(content.encode('utf-8')),
                             mimetype='text/plain',
                             as_attachment=True,
                             download_name=f"{filename}.txt")
        elif export_type == 'json':
            return send_file(io.BytesIO(content.encode('utf-8')),
                             mimetype='application/json',
                             as_attachment=True,
                             download_name=f"{filename}.json")
        elif export_type == 'pdf':
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.set_font("Arial", size=12)
            for line in content.split('\n'):
                pdf.cell(0, 10, line, ln=True)
            pdf_output = io.BytesIO()
            pdf.output(pdf_output)
            pdf_output.seek(0)
            return send_file(pdf_output,
                             mimetype='application/pdf',
                             as_attachment=True,
                             download_name=f"{filename}.pdf")
        elif export_type == 'docx':
            from docx import Document
            doc = Document()
            for line in content.split('\n'):
                doc.add_paragraph(line)
            docx_output = io.BytesIO()
            doc.save(docx_output)
            docx_output.seek(0)
            return send_file(docx_output,
                             mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                             as_attachment=True,
                             download_name=f"{filename}.docx")
        else:
            return jsonify({'error': 'Invalid export type'}), 400
    except Exception as e:
        logging.error(f"Export error: {e}")
        return jsonify({'error': 'Export failed'}), 500

if __name__ == '__main__':
    app.run(port=5000)