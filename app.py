from flask import Flask, render_template, request, jsonify
from predict import predict_emotion  # Your emotion prediction function

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        text = request.form.get('text', '')
        if text:
            result = predict_emotion(text)
        return render_template('index.html', result=result)
    
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    
    if text:
        result = predict_emotion(text)
        return jsonify(result)
    
    return jsonify({'error': 'No text provided'})

if __name__ == '__main__':
    app.run(debug=True)