# import pyttsx3
# import ollama

# engine = pyttsx3.init()
# engine.setProperty('rate', 150)
# voices = engine.getProperty('voices')       #getting details of current voice
# engine.setProperty('voice', voices[1].id)   #changing index, changes voices. 1 for female

# response = ollama.chat(model='llama3', messages=[
#   {
#     'role': 'user',
#     'content': 'Why is the sky blue? Answer in one sentence.',
#   },
# ])

# engine.say(response['message']['content'])
# engine.runAndWait()


# #print(response['message']['content'])


###################################


from gtts import gTTS
from playsound import playsound
import speech_recognition as sr
import ollama
import time

speech_recognizer = sr.Recognizer()

with sr.Microphone() as source:
  speech_recognizer.adjust_for_ambient_noise(source)

  # # Need to disable dynamic energy threshold, otherwise 
  # # SpeechRecognition won't work after a few times
  # speech_recognizer.dynamic_energy_threshold = False

  # # Seconds of non speaking audio before the speaking audio is considered a phrase
  # # Default is 0.8
  # speech_recognizer.pause_threshold = 1.5


messages_history = []
#messages_history.append({'role': 'system', 'content': ''})

while True:

  # Speech recognition
  with sr.Microphone() as source:
    print("Say something!")
    audio = speech_recognizer.listen(source)

  try:
    recognized_speech = speech_recognizer.recognize_google(audio)
    speech_recognition_success = True
  except sr.UnknownValueError:
    recognized_speech = "Google Speech Recognition could not understand audio. Please try again!"
    speech_recognition_success = False
  except sr.RequestError as error:
    recognized_speech = "Could not request results from Google Speech Recognition service; {0}. Please try again!".format(error)
    speech_recognition_success = False
  print("Finished recognizing")

  # Large language model
  if speech_recognition_success:
    messages_history.append({'role': 'user', 'content': recognized_speech})
    start_time = time.time()
    llama_response = ollama.chat(model='gemma:2b', messages=messages_history)
    end_llama = time.time()
    messages_history.append(llama_response['message'])
    print("llama: ", end_llama - start_time)

  # Text to speech
  if speech_recognition_success:
    tts = gTTS(llama_response['message']['content'], lang="en")
  else:
    tts = gTTS(recognized_speech, lang="en")
  tts.save('answer.mp3')
  end_gtts = time.time()
  print("gtts: ", end_gtts - end_llama)
  playsound("answer.mp3")


#print(response['message']['content'])

# TODO: difference between roles: system, assistant, user?
# TODO: memory of the LLM
# TODO: personna message
# TODO: voice synthesizer?
