import streamlit as st
from streamlit_chat import message
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
from PIL import Image
import io

# Désactiver le file watcher pour éviter les erreurs

args = sys.argv
import pandas as pd

# print(args[1])
dog_breeds = pd.read_csv('breed_traits.csv')

# print("Colonnes disponibles :", dog_breeds.columns.tolist())

# Supprimer avec axis=1 et errors='ignore'
dog_breeds = dog_breeds.drop('Coat Type', axis=1, errors='ignore')
dog_breeds = dog_breeds.drop('Coat Length', axis=1, errors='ignore')

# print("Colonnes après drop :", dog_breeds.columns.tolist())

# print(dog_breeds)

trait_questions = [
    "Do you like your dog to be very affectionate with the family?",
    "Should your dog get along well with young children?",
    "Is it important that your dog gets along well with other dogs?",
    "Do you prefer a dog that sheds very little?",
    "Are you willing to groom your dog frequently?",
    "Is the dog's drooling level an important criterion for you?",
    "Do you want a dog that is sociable with strangers?",
    "Do you want a very playful dog?",
    "Are you looking for a protective dog or a good watchdog?",
    "Should your dog adapt well to different environments?",
    "Is it important that your dog is easy to train?",
    "Do you prefer a very energetic dog or rather a calm one?",
    "Is the dog's barking level a criterion for you?",
    "Do you want a dog that needs a lot of mental stimulation?"
]

st.title("Dog breed finder")

# Initialize ALL session state variables in one place
if 'quiz_data' not in st.session_state:
    st.session_state.quiz_data = {
        'user_input': [],
        'openai_response': [],
        'current_question_index': 0,
        'scores': [],
        'questions': trait_questions,
        'quiz_complete': False
    }

def handle_answer(answer):
    """Process user answer and move to next question"""
    answer_lower = answer.lower().strip()
    
    if answer_lower in ['mid', 'low', 'high']:
        # Convert response to score
        if answer_lower == 'mid':
            score = 3
        elif answer_lower == 'high':
            score = 5
        else:  # low
            score = 0
        
        current_question = st.session_state.quiz_data['questions'][st.session_state.quiz_data['current_question_index']]
        
        # Store the data
        st.session_state.quiz_data['openai_response'].append(current_question)
        st.session_state.quiz_data['user_input'].append(f"Your answer: {answer} (score: {score})")
        st.session_state.quiz_data['scores'].append(score)
        
        # Move to next question or complete quiz
        st.session_state.quiz_data['current_question_index'] += 1
        
        if st.session_state.quiz_data['current_question_index'] >= len(st.session_state.quiz_data['questions']):
            st.session_state.quiz_data['quiz_complete'] = True
        
        st.rerun()
    else:
        st.warning("Please answer with 'mid', 'low', or 'high' only.")

def reset_quiz():
    """Reset the quiz to start over"""
    st.session_state.quiz_data = {
        'user_input': [],
        'openai_response': [],
        'current_question_index': 0,
        'scores': [],
        'questions': trait_questions,
        'quiz_complete': False
    }
    st.rerun()

def transform_breed_name(breed_name):
    breed_name = breed_name.lower()
    name_split = breed_name.split()
    for i in range(len(name_split)):
        if (name_split[i].endswith('s')):
            name_split[i] = name_split[i][:-1]
    return ' '.join(name_split) + ' dog'

def display_dog_image(breed_name):
    """Nouvelle fonction pour afficher l'image"""
    image_url, image_content = fetch_dog_image_from_github(breed_name)
    
    if image_content:
        try:
            # Convertir le contenu bytes en image
            image = Image.open(io.BytesIO(image_content))
            st.image(image, caption=breed_name, use_container_width=True)
            return True
        except Exception as e:
            st.error(f"❌ Erreur d'affichage: {e}")
            return False
    return False

def fetch_dog_image_from_github(breed_name):
    base_url = "https://raw.githubusercontent.com/maartenvandenbroeck/Dog-Breeds-Dataset/master"
    for img_num in range(1, 10):
            # Try different file extensions
            for extension in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                # Encoder le nom du dossier pour les URLs (les espaces deviennent %20)
                encoded_folder = breed_name.replace(' ', '%20')
                image_url = f"{base_url}/{encoded_folder}/Image_{img_num}{extension}"
                
                try:
                    response = requests.get(image_url, timeout=3)
                    if response.status_code == 200:
                        st.success(f"✅ Image trouvée: {image_url}")
                        return image_url, response.content
                except requests.exceptions.RequestException:
                    continue
    
    st.error(f"❌ Aucune image trouvée pour {breed_name}")
    return None, None


def trouver_races_compatibles(df, preferences_liste):
    """
    df: DataFrame avec colonnes [race, caract1, caract2, ..., caractN]
    preferences_liste: liste [val1, val2, ..., valN] dans le même ordre que les colonnes
    """
    # Séparer la colonne race des caractéristiques
    races = df['Breed']
    caracteristiques = df.drop('Breed', axis=1)
    
    # Convertir en numpy array
    vecteur_utilisateur = np.array(preferences_liste).reshape(1, -1)
    matrice_caracteristiques = caracteristiques.values
    
    # Calculer la similarité cosinus
    similarites = cosine_similarity(vecteur_utilisateur, matrice_caracteristiques)
    
    # Créer le résultat
    resultat = pd.DataFrame({
        'race': races,
        'score_compatibilite': similarites[0]
    })
    # print(similarites[0])
    return resultat.nlargest(3, 'score_compatibilite')

if not st.session_state.quiz_data['quiz_complete']:
    # Quiz is still in progress
    current_idx = st.session_state.quiz_data['current_question_index']
    
    if current_idx < len(st.session_state.quiz_data['questions']):
        current_question = st.session_state.quiz_data['questions'][current_idx]
        st.subheader(f"Question {current_idx + 1}: {current_question}")
        
        answer = st.text_input("Write your answer (mid, low, or high):", 
                             key=f"input_{current_idx}")
        
        if answer:
            handle_answer(answer)
    
    if st.session_state.quiz_data['user_input']:
        st.subheader("Previous Answers:")
        for i in range(len(st.session_state.quiz_data['user_input'])):
            message(st.session_state.quiz_data['openai_response'][i],
                    avatar_style="miniavs", is_user=True,
                    key=f"q_{i}")
            message(st.session_state.quiz_data["user_input"][i],
                    key=f"a_{i}", avatar_style="icons")

else:
    st.subheader("🎉 All questions completed!")
    # print(trouver_races_compatibles(dog_breeds, st.session_state.quiz_data['scores']))
    st.write("Based on your answers, here are the top 3 compatible dog breeds for you:")
    top_breeds = trouver_races_compatibles(dog_breeds, st.session_state.quiz_data['scores'])
    print(st.session_state.quiz_data['scores'])
    for index, row in top_breeds.iterrows():
        st.write(f"- Breed: {row['race']}, Compatibility Score: {row['score_compatibilite']:.4f}")
        try:
            display_dog_image(transform_breed_name(row['race']))
        except Exception as e:
            st.error(f"❌ Erreur lors de la récupération de l'image: {e}")
    if st.button("Start Over"):
        reset_quiz()