import numpy as np
import scipy.io.wavfile as sc
from gtts import gTTS
from pydub import AudioSegment
from playsound import playsound

def diode(signalArray):
    """
    Apply an approximation of the diode non linearity model.
    The approximation of the diode is described by:

            { 0           , if x <= 0
    f(x) = |
            { 0.1*x^(1.7) , if x > 0

    :param signalArray: The signal to be altered.
    :return: The signal altered by the diode non linearity.
    """

    diodeArray = [0.1*(x**1.7) if x > 0 else 0.0 for x in signalArray]

    return np.array(diodeArray)

def diodeRingModulator(intputFileName):
    """
    Simulate a diode ring modulator electrical circuit.
    Alter the audio file containing the text to be said to make it sounds
    more robotic like.

    :param intputFileName: Name of the audio file containing the voice to
                            be altered.
    """

    # Read the audio file
    [_, data] = sc.read(intputFileName)

    # Get maximum absolute value of input signal
    maxVal = max(abs(data))

    # Scale down the input signal
    scaledData = data/maxVal

    # Create carrier signal
    fCarrier = 300
    t = np.linspace(0, len(scaledData), len(scaledData))
    carrier = np.sin(2*np.pi*fCarrier*t)

    # Compute output of the ring modulator circuit
    topFirst = carrier + 0.5*scaledData
    top = diode(topFirst) + diode(-topFirst)

    bottomFirst = carrier - 0.5*scaledData
    bottom = diode(bottomFirst) + diode(-bottomFirst)

    output = top - bottom

    # Scale back
    output = 5*maxVal*output

    # Save the signal
    sc.write('alteredVoice.wav', 22050, np.int16(output))



tts = gTTS("this is a test", lang="en")
tts.save('voiceToAlter.mp3')
sound = AudioSegment.from_mp3('voiceToAlter.mp3')
sound.export('voiceToAlter.wav', format='wav')

# Alter the previously created audio file
diodeRingModulator('voiceToAlter.wav')

# Play the altered audio file
sound = AudioSegment.from_wav("alteredVoice.wav")
sound.export("alteredVoice.mp3", format='mp3')
playsound("alteredVoice.mp3")