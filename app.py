from flask import Flask,request,render_template
import numpy as np
import pandas as pd
import sklearn
import pickle

#importing model
model = pickle.load(open('model.pkl','rb'))

# creating flask app
app = Flask(__name__)



@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict',methods=['POST'])
def predict():
    N = int(request.form['Nitrogen'])
    P = int(request.form['Phosphorus'])
    K = int(request.form['Potassium'])
    Temperature = float(request.form['temperature'])
    Humidity = float(request.form['Humidity'])
    Ph = float(request.form['Ph'])
    Rainfall = float(request.form['Rainfall'])

    feature_list = [N,P,K,Temperature,Humidity,Ph,Rainfall]
    single_pred = np.array(feature_list).reshape(1,-1)

    prediction = model.predict(single_pred)

    crop_dict = {
    1:'rice',
    2:'maize',
    3:'chickpea',
    4:'kidneybeans',
    5:'pigeonpeas',
    6:'mothbeans',
    7:'mungbean',
    8:'blackgram',
    9:'lentil',
    10:'pomegranate',
    11:'banana',
    12:'mango',
    13:'grapes',
    14:'watermelon',
    15:'muskmelon',
    16:'apple',
    17:'orange',
    18:'papaya',
    19:'coconut',
    20:'cotton',
    21:'jute',
    22:'coffee'
    }
    if prediction[0] in crop_dict:
        crop = crop_dict[prediction[0]]
        result = f'{crop} is best for cultivation'
    else:
        result = 'error'

    return render_template('index.html',result=result)
#python main

if __name__ == '__main__':
    app.run(debug=True)