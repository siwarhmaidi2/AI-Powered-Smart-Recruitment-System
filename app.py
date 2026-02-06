from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import threading
import time
import os
import json
import re
from datetime import datetime
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import speech_recognition as sr
import subprocess
import platform
import random
import wave
import pyaudio
import matplotlib.pyplot as plt

# ✅ Import LangChain
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import LlamaCpp
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

from flask import Flask, render_template, request, jsonify
from pdf2image import convert_from_path
from ultralytics import YOLO
import pytesseract
import cv2
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from unidecode import unidecode
from datetime import datetime

app = Flask(__name__, template_folder='templates')

# -----------------------------
# Affichage de l'URL au démarrage
# -----------------------------
def show_url():
    time.sleep(2)
    print("\n" + "="*60)
    print("🚀 SERVER READY!")
    print("📍 Accès à l'interface : http://127.0.0.1:5000")
    print("="*60 + "\n")

threading.Thread(target=show_url, daemon=True).start()

# -----------------------------
# Route pour servir les fichiers statiques
# -----------------------------
@app.route('/templates/<path:filename>')
def serve_static(filename):
    return send_from_directory('templates', filename)

# Téléchargement des ressources NLTK au premier lancement
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Paramètres
UPLOAD_FOLDER = "./uploads"
OUTPUT_DIR = "./cv_pages"
OCR_RESULTS_DIR = "ocr_results"  # Dossier pour les résultats OCR nettoyés
MODEL_PATH = "model/best.pt"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OCR_RESULTS_DIR, exist_ok=True)

# Chargement du modèle YOLO
model = YOLO(MODEL_PATH)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words(['french', 'english']))

# -----------------------------
# VARIABLE GLOBALE POUR LE CV ACTUEL
# -----------------------------
current_cv_text = ""
current_cv_filename = ""

# -----------------------------
# Fonction de nettoyage du texte
# -----------------------------
def clean_text(text, remove_stopwords=True, do_lemmatize=True):
    text = unidecode(text)
    text = re.sub(r"\be\b", "-", text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = nltk.word_tokenize(text)
    if remove_stopwords:
        words = [w for w in words if w not in stop_words]
    if do_lemmatize:
        words = [lemmatizer.lemmatize(w) for w in words]

    return ' '.join(words)

# -----------------------------
# CHARGER LE DERNIER CV NETTOYÉ DEPUIS OCR_RESULTS
# -----------------------------
def load_latest_cleaned_cv():
    """Charge le dernier CV nettoyé depuis ocr_results"""
    global current_cv_text, current_cv_filename
    
    try:
        if not os.path.exists(OCR_RESULTS_DIR):
            return ""
            
        # Chercher tous les fichiers JSON d'OCR
        json_files = [f for f in os.listdir(OCR_RESULTS_DIR) if f.endswith('_ocr.json')]
        if not json_files:
            return ""
            
        # Prendre le fichier le plus récent (basé sur la modification)
        latest_file = max(json_files, key=lambda f: os.path.getmtime(os.path.join(OCR_RESULTS_DIR, f)))
        latest_path = os.path.join(OCR_RESULTS_DIR, latest_file)
        
        print(f"📁 Chargement du CV: {latest_file}")
        
        # Charger les données JSON
        with open(latest_path, 'r', encoding='utf-8') as f:
            ocr_data = json.load(f)
        
        # Reconstruire le texte du CV à partir des données OCR
        cv_text_parts = []
        
        # Parcourir toutes les détections de toutes les pages
        for detection_name, detections in ocr_data.items():
            for detection in detections:
                if 'cleaned_text' in detection and detection['cleaned_text']:
                    cv_text_parts.append(f"{detection_name.upper()}: {detection['cleaned_text']}")
        
        current_cv_text = "\n".join(cv_text_parts)
        current_cv_filename = latest_file.replace('_ocr.json', '')
        
        print(f"✅ Dernier CV chargé: {current_cv_filename} ({len(current_cv_text)} caractères)")
        return current_cv_text
        
    except Exception as e:
        print(f"❌ Erreur chargement CV depuis OCR: {e}")
        return ""

# -----------------------------
# ROUTE POUR TRAITEMENT CV AVEC OCR COMPLET
# -----------------------------
@app.route('/process_uploaded_cv', methods=['POST'])
def process_uploaded_cv():
    global xia_analyzer, current_cv_text, current_cv_filename
    
    try:
        if 'file' not in request.files:
            return jsonify({
                'status': 'error',
                'message': '❌ No file received'
            }), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'status': 'error', 
                'message': '❌ Empty filename'
            }), 400

        if not file.filename.lower().endswith('.pdf'):
            return jsonify({
                'status': 'error',
                'message': '❌ Only PDF files are accepted'
            }), 400

        # Sauvegarder le fichier temporairement
        pdf_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(pdf_path)

        # Convertir PDF → images
        pages = convert_from_path(pdf_path, dpi=300)
        image_paths = []
        for i, page in enumerate(pages):
            image_file = os.path.join(OUTPUT_DIR, f"page_{i+1}.jpg")
            page.save(image_file, "JPEG")
            image_paths.append(image_file)

        # Configuration Tesseract
        custom_config = r'--oem 3 --psm 6 -l fra+eng'

        # Boucle sur toutes les pages/images pour l'OCR COMPLET
        all_pages_results = {}
        
        for i, image_path in enumerate(image_paths):
            img = cv2.imread(image_path)
            results = model(image_path, imgsz=1024)

            # VOTRE CODE OCR COMPLET AVEC VISUALISATION
            print(f"\n{'='*60}")
            print(f"📄 TRAITEMENT PAGE {i+1}")
            print(f"{'='*60}")

            # Pour chaque résultat, on récupère l'image annotée (avec toutes les boîtes et labels)
            annotated_img = results[0].plot()  # image avec boîtes et labels

            # Convertir BGR -> RGB pour matplotlib
            annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

            plt.figure(figsize=(12,8))
            plt.title(f"Image annotée - Page {i+1}")
            plt.imshow(annotated_img_rgb)
            plt.axis("off")
            plt.show()

            # OCR sur les régions détectées avec affichage du nom de la détection
            print(f"\n{'='*60}")
            print(f"OCR RESULTS - PAGE {i+1}")
            print(f"{'='*60}")
            
            # Dictionnaire pour regrouper les résultats par type
            results_by_type = {}

            for j, detection in enumerate(results[0].boxes):
                # Récupérer les coordonnées de la boîte
                x1, y1, x2, y2 = detection.xyxy[0].cpu().numpy().astype(int)
                
                # Récupérer le nom de la détection (label)
                class_id = int(detection.cls[0].cpu().numpy())
                detection_name = model.names[class_id]  # "name", "skills", "education", etc.
                
                # Extraire la région d'intérêt (ROI) de l'image originale
                roi = img[y1:y2, x1:x2]
                
                # Pré-traiter l'image pour améliorer l'OCR
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                
                # Appliquer un seuil pour améliorer la lisibilité
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # Appliquer l'OCR Tesseract
                try:
                    raw_text = pytesseract.image_to_string(thresh, config=custom_config)
                    raw_text = raw_text.strip()
                    
                    # Afficher les résultats seulement si du texte a été détecté
                    if raw_text:
                        # Nettoyer le texte avec votre fonction
                        cleaned_text = clean_text(raw_text, remove_stopwords=True, do_lemmatize=True)
                        
                        print(f"🔍 {detection_name.upper()} (Détection {j+1}):")
                        print(f"📍 Coordonnées: ({x1}, {y1}) -> ({x2}, {y2})")
                        print(f"📝 Texte brut: {raw_text}")
                        print(f"✨ Texte nettoyé: {cleaned_text}")
                        print("-" * 50)
                        
                        # Stocker dans le dictionnaire pour JSON
                        if detection_name not in results_by_type:
                            results_by_type[detection_name] = []
                        
                        results_by_type[detection_name].append({
                            'raw_text': raw_text,
                            'cleaned_text': cleaned_text,
                            'coordinates': [int(x1), int(y1), int(x2), int(y2)]
                        })
                        
                except Exception as e:
                    print(f"❌ Erreur OCR pour la détection {j+1} ({detection_name}): {e}")

            # Afficher les résultats regroupés par type
            print(f"\n{'='*70}")
            print(f"📊 RÉSULTATS OCR GROUPÉS - PAGE {i+1}")
            print(f"{'='*70}")

            for detection_name, detections in results_by_type.items():
                print(f"\n🎯 {detection_name.upper()} ({len(detections)} détection(s)):")
                print("   " + "─" * 50)
                
                for idx, detection in enumerate(detections, 1):
                    print(f"   {idx}. 📝 '{detection['cleaned_text']}'")
                    if idx < len(detections):  # Pas de ligne vide après le dernier élément
                        print()

            # Sauvegarder dans un fichier JSON par page
            json_path = os.path.join(OCR_RESULTS_DIR, f"page_{i+1}_ocr.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results_by_type, f, indent=4, ensure_ascii=False)

            print(f"✅ Résultats OCR enregistrés : {json_path}")
            
            # Ajouter aux résultats globaux
            all_pages_results[f"page_{i+1}"] = results_by_type

        # METTRE À JOUR LE CV ACTUEL
        current_cv_text = load_latest_cleaned_cv()  # Recharger le dernier CV
        current_cv_filename = file.filename
        
        if xia_analyzer:
            xia_analyzer.cv_text = current_cv_text

        # Supprimer fichiers temporaires
        os.remove(pdf_path)
        for path in image_paths:
            if os.path.exists(path):
                os.remove(path)

        return jsonify({
            'status': 'success',
            'message': '✅ CV uploaded and processed successfully!',
            'cv_text_preview': current_cv_text[:500] + '...' if len(current_cv_text) > 500 else current_cv_text,
            'analysis_ready': True,
            'filename': current_cv_filename,
            'pages_processed': len(image_paths),
            'ocr_files_created': len([f for f in os.listdir(OCR_RESULTS_DIR) if f.endswith('_ocr.json')])
        })
        
    except Exception as e:
        print(f"❌ Error processing CV: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'❌ Error processing CV: {str(e)}'
        }), 500

# -----------------------------
# Variables globales
# -----------------------------
xia_analyzer = None
courses_df = None
llm = None
qa_chain = None
voice_interface = None

# État de l'entretien pour suivre la conversation
interview_session = {
    'active': False,
    'current_question': None,
    'use_voice': False
}

# -----------------------------
# INTERFACE VOCALE COMPLÈTE (RECONNAISSANCE + SYNTHÈSE)
# -----------------------------
class VoiceInterface:
    def __init__(self):
        try:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
            self.system = platform.system()
            self.voice_available = True
            
            # Ajuster le bruit ambiant
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            print("✅ Voice interface activated with speech recognition")
        except Exception as e:
            print(f"❌ Voice interface not available: {e}")
            self.voice_available = False
    
    def speak(self, text):
        """Speak the text in English"""
        print(f"🤖 {text}")
        if not self.voice_available:
            return
            
        try:
            if self.system == "Windows":
                safe_text = text.replace('"', '\\"').replace("'", "''")
                ps_command = f'''
                Add-Type -AssemblyName System.Speech
                $speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
                $speech.SelectVoice("Microsoft Zira Desktop")
                $speech.Speak("{safe_text}")
                '''
                subprocess.run(['powershell', '-Command', ps_command], 
                             capture_output=True, timeout=10)
            elif self.system == "Darwin":  # macOS
                subprocess.run(['say', text], timeout=10)
            elif self.system == "Linux":
                subprocess.run(['espeak', text], timeout=10)
        except Exception as e:
            print(f"❌ Speech synthesis error: {e}")
    
    def listen(self, timeout=10):
        """Écouter et transcrire la voix de l'utilisateur"""
        if not self.voice_available:
            return None
            
        try:
            print("🎤 Écoute en cours... parlez maintenant")
            with self.microphone as source:
                # Réajuster le bruit ambiant
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                # Écouter l'audio avec timeout
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=15)
            
            print("🔄 Transcription en cours...")
            # Utiliser Google Speech Recognition
            text = self.recognizer.recognize_google(audio, language="en-US")
            print(f"📝 Texte transcrit: {text}")
            return text
            
        except sr.WaitTimeoutError:
            print("⏰ Timeout: Aucune parole détectée")
            return None
        except sr.UnknownValueError:
            print("❌ Impossible de comprendre l'audio")
            return None
        except sr.RequestError as e:
            print(f"❌ Erreur service reconnaissance: {e}")
            return None
        except Exception as e:
            print(f"❌ Erreur écoute: {e}")
            return None

# -----------------------------
# MODULE XIA - CV ANALYZER (identique à votre version)
# -----------------------------
class CVXIAnalyzer:
    def __init__(self, courses_df, document_text, voice_interface=None, llm=None):
        self.courses_df = courses_df
        self.cv_text = document_text
        self.voice = voice_interface
        self.llm = llm
        
    def set_cv_text(self, cv_text):
        """Méthode pour mettre à jour le texte du CV"""
        self.cv_text = cv_text
        print(f"✅ CV text updated in analyzer, length: {len(cv_text)}")
        
    def speak(self, text):
        """Speak the text if voice interface is available"""
        if self.voice:
            self.voice.speak(text)
        else:
            print(f"🤖 {text}")

    def start_interview_simulation(self, use_voice=False):
        """Launch interview simulation avec support vocal complet"""
        if not self.llm:
            return "❌ LLaMA model not loaded for interview simulation"
            
        try:
            # Load interview questions dataset
            with open("hr_interview_questions_dataset.json", "r", encoding="utf-8") as f:
                questions_dataset = json.load(f)
            
            # Get random question
            question_data = random.choice(questions_dataset)
            question_text = question_data["question"]
            
            # Même affichage que votre code
            response = "🎯 JOB INTERVIEW SIMULATION\n" + "="*70 + "\n"
            response += "🤖 Welcome to the interview simulation!\n"
            
            if use_voice and self.voice and self.voice.voice_available:
                response += "🎤 VOICE MODE ACTIVATED - Answer by speaking\n"
                # Parler la question
                self.speak(f"Interview question: {question_text}")
            else:
                response += "⌨️ TEXT MODE - Type your answers\n"
            
            response += "\n🤖 Interviewer :\n" + question_text + "\n"
            response += "\n💬 Your answer : "
            
            return {
                "status": "interview_question",
                "question": question_text,
                "message": response,
                "use_voice": use_voice
            }
            
        except FileNotFoundError:
            return "❌ Interview questions file not found."
        except Exception as e:
            return f"❌ Error starting interview: {str(e)}"

    def generate_interview_feedback(self, question, candidate_answer):
        """Generate feedback for interview answer"""
        if not self.llm:
            return "❌ LLaMA model not loaded for feedback generation"
            
        feedback_prompt = f"""
You are an experienced HR coach. Analyze the candidate's answer below in the context of a professional job interview.
CV: {self.cv_text}

Interview Question: {question}

Candidate Answer: {candidate_answer}

Give constructive feedback by explaining the strengths, the weaknesses, and how to improve the answer.
Respond in English.
"""
        try:
            feedback = self.llm(feedback_prompt)
            return feedback
        except Exception as e:
            return f"❌ Error generating feedback: {str(e)}"

    # TOUTES VOS MÉTHODES ORIGINALES PRÉSERVÉES (IDENTIQUES)
    def detect_anomalies(self):
        """Module XIA - Anomaly detection"""
        if not self.cv_text:
            return ["❌ No CV loaded"]
            
        anomalies = []
        
        # 1. Inconsistent dates detection
        date_pattern = r'\b(19|20)\d{2}\b'
        dates = re.findall(date_pattern, self.cv_text)
        years = [int(date) for date in dates if 1900 <= int(date) <= datetime.now().year + 5]
        
        if years:
            current_year = datetime.now().year
            future_dates = [year for year in years if year > current_year + 2]
            if future_dates:
                anomalies.append(f"📅 Future dates too far: {future_dates}")
            
            if len(years) >= 3:
                sorted_years = sorted(years)
                if sorted_years != years:
                    anomalies.append("📅 Potentially inconsistent chronological order")
        
        # 2. Duplicate detection
        lines = [line.strip() for line in self.cv_text.split('\n') if len(line.strip()) > 20]
        line_counts = Counter(lines)
        duplicates = [line for line, count in line_counts.items() if count > 1]
        if duplicates:
            anomalies.append(f"🔍 {len(duplicates)} potential duplicates detected")
        
        # 3. Abnormal durations
        duration_pattern = r'(\d+)\s*(an|année|ans|year|years)'
        durations = re.findall(duration_pattern, self.cv_text.lower())
        for duration, unit in durations:
            if int(duration) > 60:
                anomalies.append(f"⏰ Potentially abnormal duration: {duration} {unit}")
        
        return anomalies if anomalies else ["✅ No critical anomalies detected"]
    
    def improve_wording(self):
        """Module XIA - Wording improvement"""
        if not self.cv_text:
            return ["❌ No CV loaded"]
            
        improvements = []
        
        weak_phrases = {
            "j'ai fait": "j'ai réalisé",
            "j'étais responsable de": "j'ai managé",
            "j'ai aidé à": "j'ai contribué à",
            "je sais": "je maîtrise",
            "très bon": "excellent",
            "assez bon": "compétent"
        }
        
        for weak, strong in weak_phrases.items():
            if weak in self.cv_text.lower():
                improvements.append(f"💡 Replace '{weak}' with '{strong}'")
        
        action_verbs = ["développé", "créé", "optimisé", "géré", "dirigé", "implémenté", "amélioré", "augmenté"]
        missing_verbs = [verb for verb in action_verbs if verb not in self.cv_text.lower()]
        
        if missing_verbs:
            improvements.append(f"🚀 Recommended action verbs: {', '.join(missing_verbs[:3])}")
        
        return improvements if improvements else ["✅ Wording already optimized"]
    
    def extract_ats_keywords(self):
        """Module XIA - Automatic skills detection"""
        if not self.cv_text:
            return ["❌ No CV loaded"]
        
        if not self.llm:
            return ["❌ LLaMA model not loaded for skills detection"]
        
        skills_prompt = PromptTemplate(
            input_variables=["cv_text"],
            template="""Extract the main skills and competencies from this CV. Return only a comma-separated list.
            
            CV: {cv_text}
            
            Skills:"""
        )
        
        try:
            skills_chain = LLMChain(llm=self.llm, prompt=skills_prompt)
            skills_result = skills_chain.run({"cv_text": self.cv_text[:1500]})
            detected_skills = [s.strip() for s in skills_result.split(",") if s.strip()]
            
            if detected_skills:
                return [f"✅ Skills detected: {', '.join(detected_skills[:10])}"]
            else:
                return ["❌ No skills detected"]
        except Exception as e:
            return [f"❌ Analysis error: {str(e)}"]
    
    def calculate_cv_score(self):
        """Module XIA - CV scoring simplified"""
        if not self.cv_text:
            return 0, ["❌ No CV loaded"]
            
        score = 85
        reasons = ["Base score: 85"]
        
        sections = ['expérience', 'formation', 'compétence', 'education', 'skills']
        found_sections = sum(1 for section in sections if section in self.cv_text.lower())
        if found_sections >= 2:
            score += 10
            reasons.append("Main sections: +10")
        
        word_count = len(self.cv_text.split())
        if 200 <= word_count <= 1000:
            score += 5
            reasons.append("Appropriate length: +5")
        
        return max(0, min(100, score)), reasons

    def match_job_description(self, job_description):
        """CV matching with job description"""
        if not self.cv_text or not job_description.strip():
            return 0, ["❌ No CV loaded or empty description"], []
        
        if not self.llm:
            return 0, ["❌ LLaMA model not loaded for job matching"], []
        
        try:
            # KEYWORDS EXTRACTION
            def extract_words(text):
                words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', text.lower())
                return set(words)
            
            cv_words = extract_words(self.cv_text)
            job_words = extract_words(job_description)
            common_keywords = cv_words.intersection(job_words)
            
            # PERCENTAGE SCORE CALCULATION
            if job_words:
                match_percentage = min(100, round((len(common_keywords) / len(job_words)) * 100, 1))
            else:
                match_percentage = 0
            
            # PERCENTAGE → SCORE/10 CONVERSION
            score_10 = max(1, round(match_percentage / 10))
            
            # COMPATIBILITY DETERMINATION
            if match_percentage >= 70:
                compatibility = "🎯 Excellent compatibility"
            elif match_percentage >= 50:
                compatibility = "✅ Good compatibility"
            elif match_percentage >= 30:
                compatibility = "⚠️ Moderate compatibility"
            else:
                compatibility = "❌ Low compatibility"
            
            # LLM ANALYSIS WITH EXPLICIT SCORE/10 REQUEST
            if match_percentage < 15:
                match_analysis = f"🔍 Compatibility too low for detailed analysis.\n📈 Estimated score: {score_10}/10"
            else:
                # PROMPT WITH SCORE/10 REQUEST
                score_prompt = PromptTemplate(
                    input_variables=["cv_text", "job_description"],
                    template="""Analyze CV-job compatibility in 2-3 sentences. End with: "In summary, the compatibility score is X/10"

    CV: {cv_text}
    JOB: {job_description}

    Response in English:"""
                )
                
                try:
                    analysis_chain = LLMChain(llm=self.llm, prompt=score_prompt)
                    match_analysis = analysis_chain.run({
                        "cv_text": self.cv_text[:1000],
                        "job_description": job_description[:800]
                    })
                except Exception as e:
                    match_analysis = f"✅ Your CV shows relevant skills for this field.\n📈 Estimated score: {score_10}/10"
            
        except Exception as e:
            # FALLBACK
            match_percentage = 50
            score_10 = 5
            compatibility = "✅ Average compatibility"
            match_analysis = f"🔍 Your technical profile matches the general requirements of the position.\n📈 Estimated score: {score_10}/10"
            common_keywords = set()
        
        # DETAILS CONSTRUCTION
        details = [
            f"📊 Matching score: {match_percentage}%",
            f"🔍 {compatibility}",
            f"🔑 Common keywords: {len(common_keywords)}",
        ]
        
        if common_keywords:
            examples = ", ".join(list(common_keywords)[:8])
            details.append(f"🧩 Examples: {examples}")
        
        details.extend([
            "\n📋 Analysis:",
            match_analysis
        ])
        
        return match_percentage, details, compatibility

# -----------------------------
# FONCTION DE RECOMMANDATION DE COURS
# -----------------------------
def get_recommended_courses(cv_text, courses_df, top_n=8):
    """Recommend most relevant courses from dataset"""
    if not cv_text:
        return "❌ No CV loaded"
        
    try:
        courses_df['search_text'] = (
            courses_df['Title'].fillna('') + ' ' + 
            courses_df['Short Intro'].fillna('') + ' ' +
            courses_df['Skills'].fillna('') + ' ' +
            courses_df['Category'].fillna('') + ' ' +
            courses_df['What you learn'].fillna('')
        )
        
        vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        all_texts = [cv_text] + courses_df['search_text'].tolist()
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
        top_indices = np.argsort(similarities)[-top_n:][::-1]
        
        recommendations = []
        for idx in top_indices:
            course = courses_df.iloc[idx]
            
            title = course.get('Course Title')
            if pd.isna(title):
                title = course.get('Title', 'N/A')
            
            url = course.get('Course URL')
            if pd.isna(url):
                url = course.get('URL', '#')
            
            description = course.get('Course Short Intro')
            if pd.isna(description):
                description = course.get('Short Intro', '')
            if pd.isna(description) or description == '':
                description = None
            else:
                description = str(description)
            
            site = course.get('Site', '')
            level = course.get('Level', '')
            rating = course.get('Rating', '')
            
            course_info = f"📘 {title}"
            if site and not pd.isna(site):
                course_info += f" ({site})"
            if level and not pd.isna(level):
                course_info += f" - {level}"
            if rating and not pd.isna(rating):
                course_info += f" ⭐ {rating}"
            course_info += f"\n🔗 {url}"
            
            if description:
                course_info += f"\n📝 {description}"
            
            recommendations.append(course_info)
        
        return "\n\n".join(recommendations) if recommendations else "❌ No courses found"
    
    except Exception as e:
        return f"❌ Error finding courses: {str(e)}"

# -----------------------------
# 1️⃣ Chargement du texte OCR depuis ocr_results
# -----------------------------
def load_ocr_text():
    """Charge le dernier CV nettoyé depuis ocr_results"""
    return load_latest_cleaned_cv()

# -----------------------------
# 2️⃣ Initialisation des modèles
# -----------------------------
def initialize_models():
    global llm, qa_chain
    
    try:
        # Charger les embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Charger le texte OCR depuis ocr_results
        cv_text = load_ocr_text()
        
        if not cv_text:
            cv_text = "No CV uploaded yet. Please upload a CV to start analysis."
            print("⚠️ No CV found in ocr_results, using default message")
        
        # Créer la base vectorielle
        vectordb = Chroma.from_texts([cv_text], embedding=embeddings)
        print("✅ VectorDB créé.")
        
        # Configurer LLaMA
        llm = LlamaCpp(
            model_path="model/llama-2-7b-chat.Q4_K_M.gguf",
            n_ctx=4096,
            temperature=0.1,
            max_tokens=4000,
            top_p=0.9,
            repeat_penalty=1.1
        )
        
        # Créer la chaine QA
        retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        
        print("✅ Modèles LLaMA et QA chain initialisés.")
        return cv_text
        
    except Exception as e:
        print(f"❌ Erreur initialisation modèles: {e}")
        return "No CV uploaded yet. Please upload a CV to start analysis."

# -----------------------------
# Chargement des modules
# -----------------------------
def load_modules():
    global xia_analyzer, courses_df, current_cv_text, voice_interface, llm
    
    try:
        print("🔄 Chargement des modules RAG...")
        
        # Charger le dataset
        courses_df = pd.read_csv("Online_Courses.csv")
        print(f"✅ Dataset chargé: {len(courses_df)} cours")
        
        # Initialiser les modèles
        current_cv_text = initialize_models()
        
        # Initialiser l'interface vocale
        voice_interface = VoiceInterface()
        
        # Initialiser l'analyzer avec LLaMA
        xia_analyzer = CVXIAnalyzer(courses_df, current_cv_text, voice_interface, llm)
        
        print("✅ Tous les modules RAG chargés avec succès !")
        
    except Exception as e:
        print(f"❌ Erreur lors du chargement des modules : {e}")

# -----------------------------
# NOUVELLE ROUTE POUR LA RECONNAISSANCE VOCALE
# -----------------------------
@app.route("/voice_input", methods=["POST"])
def voice_input():
    """Route pour capturer l'entrée vocale"""
    global voice_interface
    
    if not voice_interface or not voice_interface.voice_available:
        return jsonify({
            "status": "error",
            "text": "❌ Voice interface not available"
        })
    
    try:
        # Capturer la voix
        spoken_text = voice_interface.listen(timeout=15)
        
        if spoken_text:
            return jsonify({
                "status": "success",
                "text": spoken_text
            })
        else:
            return jsonify({
                "status": "error", 
                "text": "❌ No speech detected or could not understand"
            })
            
    except Exception as e:
        return jsonify({
            "status": "error",
            "text": f"❌ Voice recognition error: {str(e)}"
        })

# -----------------------------
# ROUTE POUR VÉRIFIER LE CV ACTUEL
# -----------------------------
@app.route("/current_cv_status", methods=["GET"])
def current_cv_status():
    global current_cv_text, current_cv_filename
    return jsonify({
        "has_cv": bool(current_cv_text and current_cv_text != "No CV uploaded yet. Please upload a CV to start analysis."),
        "text_length": len(current_cv_text) if current_cv_text else 0,
        "filename": current_cv_filename,
        "preview": current_cv_text[:200] + "..." if current_cv_text and len(current_cv_text) > 200 else current_cv_text
    })

# -----------------------------
# Routes Flask
# -----------------------------
@app.route("/")
def home():
    print("📍 Accès à la page principale")
    return render_template("Candidat_assistant.html")

@app.route("/debug")
def debug():
    global current_cv_text, current_cv_filename
    return f"""
    <html>
        <body style='background:black;color:#0f0;padding:20px;'>
            <h2>✅ Flask fonctionne</h2>
            <p>Modules chargés : {xia_analyzer is not None}</p>
            <p>LLaMA chargé : {llm is not None}</p>
            <p>CV actuel chargé : {bool(current_cv_text)}</p>
            <p>Fichier CV : {current_cv_filename}</p>
            <p>Longueur CV : {len(current_cv_text) if current_cv_text else 0}</p>
            <p>Entretien actif : {interview_session['active']}</p>
            <p>Interface vocale : {voice_interface.voice_available if voice_interface else 'Non chargée'}</p>
            <a href='/' style='color:#0f0;'>➡️ Retour à l'interface</a>
        </body>
    </html>
    """

@app.route("/status")
def status():
    global current_cv_text
    return jsonify({
        "loading": xia_analyzer is None, 
        "ready": xia_analyzer is not None,
        "llm_loaded": llm is not None,
        "interview_active": interview_session['active'],
        "voice_available": voice_interface.voice_available if voice_interface else False,
        "has_cv": bool(current_cv_text and current_cv_text != "No CV uploaded yet. Please upload a CV to start analysis.")
    })

@app.route("/chat", methods=["POST"])
def chat():
    global xia_analyzer, courses_df, qa_chain, llm, interview_session, voice_interface, current_cv_text

    if not xia_analyzer:
        return jsonify({
            "status": "error",
            "response": "❌ Modules pas encore chargés, réessayez dans quelques secondes."
        })

    user_message = request.json.get("message", "").strip()
    user_message_lower = user_message.lower()
    response_text = "💬 Je n'ai pas compris votre demande."

    try:
        # VÉRIFIER SI UN CV EST DISPONIBLE POUR LES ANALYSES
        requires_cv_analysis = any(word in user_message_lower for word in [
            'analysis', 'score', 'positive', 'anomaly', 'wording', 'ats', 
            'course', 'interview', 'match', 'skill', 'strength', 'weakness',
            'improve', 'advice', 'recommend', 'compatibility', 'job',
            'good', 'strong', 'weak', 'point', 'points', 'feedback'
        ])

        if requires_cv_analysis and (not current_cv_text or current_cv_text == "No CV uploaded yet. Please upload a CV to start analysis."):
            return jsonify({
                "status": "error",
                "response": "❌ Please upload a CV first using the 'Upload CV' button to use analysis features."
            })

        # FORCER l'utilisation du CV actuel pour TOUTES les analyses
        if xia_analyzer:
            xia_analyzer.cv_text = current_cv_text

        # Job matching
        if any(word in user_message_lower for word in ['matching', 'job', 'position', 'employment', 'description', 'compatibility', 'match']):
            job_description = user_message.replace('match', '').replace('job', '').replace('matching', '').strip()
            if job_description and len(job_description) > 10:
                try:
                    match_score, details, compatibility = xia_analyzer.match_job_description(job_description)
                    response_text = f"🎯 Job compatibility analysis\n" + "="*50 + f"\n"
                    for detail in details:
                        response_text += detail + "\n"
                    response_text += "="*50
                    
                    # Parler le résultat principal
                    if voice_interface:
                        voice_interface.speak(f"Job compatibility analysis complete. Match score: {match_score} percent")
                except Exception as e:
                    response_text = f"❌ Error in job matching: {str(e)}"
            else:
                response_text = "🔍 For job compatibility analysis, please provide a job description."

        # INTERVIEW SIMULATION AVEC SUPPORT VOCAL
        elif any(word in user_message_lower for word in ['interview', 'simulation', 'entretien', 'hr interview']):
            # Vérifier si l'utilisateur veut utiliser la voix
            use_voice = 'voice' in user_message_lower
            
            # Démarrer la simulation d'entretien
            result = xia_analyzer.start_interview_simulation(use_voice=use_voice)
            
            if isinstance(result, dict) and result.get("status") == "interview_question":
                interview_session = {
                    'active': True,
                    'current_question': result["question"],
                    'use_voice': result["use_voice"]
                }
                response_text = result["message"]
                
                # Si mode vocal, parler la question
                if use_voice and voice_interface and voice_interface.voice_available:
                    voice_interface.speak(f"Interview question: {result['question']}")
            else:
                response_text = result

        # RÉPONSE À UNE QUESTION D'ENTRETIEN EN COURS
        elif interview_session['active'] and interview_session['current_question']:
            # L'utilisateur répond à la question d'entretien en cours
            if user_message_lower in ['stop', 'quit', 'exit']:
                response_text = "👋 End of interview simulation."
                interview_session = {'active': False, 'current_question': None, 'use_voice': False}
            else:
                # Générer le feedback
                feedback = xia_analyzer.generate_interview_feedback(
                    interview_session['current_question'], 
                    user_message
                )
                
                response_text = f"""🙋‍♂️ Candidate :\n{user_message}\n""" + "-" * 60 + f"""
📝 Feedback :\n{feedback}

➡️ Next question? Type 'interview' to continue or 'stop' to end."""
                
                # Parler le feedback si mode vocal
                if interview_session['use_voice'] and voice_interface:
                    voice_interface.speak(f"Feedback on your answer: {feedback[:100]}...")
                
                # Réinitialiser pour la prochaine question
                interview_session = {'active': False, 'current_question': None, 'use_voice': False}

        # ANALYSE DES POINTS POSITIFS - CONDITION AMÉLIORÉE
        elif any(word in user_message_lower for word in [
            'positive', 'strength', 'strong point', 'good point', 'what is good',
            'good points', 'positive aspects', 'strengths', 'advantages',
            'what are my strengths', 'highlight', 'best parts', 'strongest'
        ]):
            # Analyse spécifique des points positifs
            if llm:
                try:
                    prompt = f"""
                    Analyze this CV and list the main positive points and strengths. Be specific and constructive.
                    
                    CV Content:
                    {current_cv_text}
                    
                    Provide a clear list of positive aspects in bullet points. Focus on:
                    - Technical skills and expertise
                    - Experience and achievements  
                    - Education and certifications
                    - Language and soft skills
                    - Any notable accomplishments
                    
                    Respond in English with a structured analysis:
                    """
                    
                    analysis = llm(prompt)
                    response_text = f"✅ **Positive Points of Your CV:**\n\n{analysis}"
                    
                    if voice_interface:
                        voice_interface.speak("Here are the positive points from your CV")
                        
                except Exception as e:
                    response_text = f"❌ Error analyzing positive points: {str(e)}"
            else:
                response_text = "❌ Analysis module not available"

        # Module XIA - Anomaly detection
        elif any(word in user_message_lower for word in ['anomaly', 'inconsistency', 'error', 'problem', 'anomalie', 'problème']):
            results = xia_analyzer.detect_anomalies()
            response_text = "🔍 Analyzing anomalies...\n" + "\n".join(results)
            if voice_interface:
                voice_interface.speak("Anomaly analysis complete")

        # Module XIA - Wording improvement
        elif any(word in user_message_lower for word in ['wording', 'improvement', 'amelioration', 'formulation']):
            results = xia_analyzer.improve_wording()
            response_text = "✍️ Analyzing wording...\n" + "\n".join(results)
            if voice_interface:
                voice_interface.speak("Wording improvement analysis complete")

        # Module XIA - ATS keywords
        elif any(word in user_message_lower for word in ['ats', 'keyword', 'recruitment', 'skill', 'competence', 'compétence']):
            results = xia_analyzer.extract_ats_keywords()
            response_text = "🔑 Analyzing skills...\n" + "\n".join(results)
            if voice_interface:
                voice_interface.speak("Skills analysis complete")

        # Module XIA - Scoring
        elif any(word in user_message_lower for word in ['score', 'rating', 'evaluation', 'note']):
            score, reasons = xia_analyzer.calculate_cv_score()
            response_text = f"📊 Calculating score...\n📊 Score: {score}/100\n"
            for reason in reasons:
                response_text += f"• {reason}\n"
            if voice_interface:
                voice_interface.speak(f"Your CV score is {score} out of 100")

        # Recommended courses
        elif any(word in user_message_lower for word in ['course', 'training', 'formation', 'cours', 'learning']):
            results = get_recommended_courses(current_cv_text, courses_df)
            response_text = "📚 Searching for courses...\n📚 Recommended courses:\n" + results
            if voice_interface:
                voice_interface.speak("I found some recommended courses for you")

        # Complete analysis
        elif any(word in user_message_lower for word in ['analysis', 'complete', 'advice', 'analyze']):
            try:
                course_links = get_recommended_courses(current_cv_text, courses_df)
                
                prompt = PromptTemplate(
                    input_variables=["document", "course_links"],
                    template=(
                       "You are a **career coach expert**. "
                        "Analyze the CV below and produce a complete action plan to make it outstanding.\n\n"
                        "📈 Personalized Advice for a Gold-Standard CV\n\n"
                        "1️⃣ Development Plan:\n"
                        "- Training recommendations (with links): {course_links}\n"
                        "- Project suggestions: propose personal or volunteer projects to strengthen skills.\n\n"
                        "2️⃣ Structure & Design Optimization:\n"
                        "- Structure audit: provide concrete recommendations to improve readability and organization.\n"
                        "- Design advice: layout, font, white space, bullet points, etc.\n\n"
                        "CV:\n{document}\n\n"
                        "Respond only in **English**, clearly and concisely, and address the candidate directly.\n"
                        "Structure the response exactly as follows:\n\n"
                        "📈 Personalized Advice for a Gold-Standard CV\n\n"
                        "🧭 Development Plan:\n"
                        "- ...\n\n"
                        "🎨 Structure & Design Optimization:\n"
                        "- ..."
                    )
                )
                
                chain = LLMChain(llm=llm, prompt=prompt)
                result = chain.run(document=current_cv_text, course_links=course_links)
                
                score, reasons = xia_analyzer.calculate_cv_score()
                response_text = f"🔄 Complete analysis in progress...\n🤖 Complete analysis:\n{result}\n\n📊 XIA Score: {score}/100\n"
                for reason in reasons:
                    response_text += f"• {reason}\n"
                
                if voice_interface:
                    voice_interface.speak("Complete CV analysis finished")
                
            except Exception as e:
                response_text = f"❌ Error in complete analysis: {str(e)}"

        # Questions générales avec LLaMA - TOUJOURS utiliser le CV actuel
        elif qa_chain and len(user_message) > 3 and not interview_session['active']:
            try:
                # Recréer la base vectorielle avec le CV actuel à chaque fois
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vectordb = Chroma.from_texts([current_cv_text], embedding=embeddings)
                retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})
                
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=retriever,
                    return_source_documents=True
                )
                
                result = qa_chain({"query": user_message})
                answer = result["result"]
                response_text = f"🤖 Response based on your uploaded CV:\n{answer}"
                
                # Parler une version courte de la réponse
                if voice_interface and len(answer) > 0:
                    short_answer = answer[:150] + "..." if len(answer) > 150 else answer
                    voice_interface.speak(short_answer)
            except Exception as e:
                # Si LLaMA ne répond pas, utiliser une analyse générique
                response_text = f"💬 I can help you analyze your CV. Try asking about: score, skills, positive points, anomalies, courses, or interview practice."

        else:
            # Message plus utile qui n'est PAS restrictif
            response_text = "💬 I can help you analyze your CV. You can ask about:\n• Score and evaluation\n• Positive points and strengths\n• Skills and keywords\n• Anomalies and improvements\n• Course recommendations\n• Interview practice\n• Job matching"

    except Exception as e:
        response_text = f"⚠️ Internal error: {str(e)}"

    return jsonify({
        "status": "success",
        "response": response_text
    })

if __name__ == "__main__":
    print("🔄 Démarrage du serveur Flask...")

    if os.path.exists('templates/Candidat_assistant.html'):
        print("✅ Template HTML trouvé")
    else:
        print("❌ Template HTML manquant")

    # Lancer le chargement des modules
    threading.Thread(target=load_modules, daemon=True).start()

    app.run(debug=True, host='127.0.0.1', port=5000)