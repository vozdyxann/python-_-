from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")


def generate_recommendation(mood):
    prompt = f"Посоветуй один популярный фильм для человека, у которого {mood} настроение. Назови только фильм и кратко объясни почему"
    inputs = tokenizer(prompt, return_tensors="pt") #"fdfd" -> [53, 4, 34, 4]

    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.9,
        temperature=0.7
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True) #[545, 5, 23, 5] -> "hello"
    return text[len(prompt):].strip()

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""
    score = 0

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0] #[{label: "POSITIVE", text:}, {tokens: 204}, {}]
        label = result["label"]
        score = result["score"] #0.985475754754 -> 98
        print(result)

        if label == "POSITIVE":
            mood = "хорошее"
        elif label == "NEGATIVE":
            mood = "плохое"
        else:
            mood = "нейтральное"
        
        ai_text = generate_recommendation(mood)
        recommendation = f"Настроение: {mood}. <br> Рекомендация: {ai_text}"

    return render_template("index.html", score=int(score // 0.01), recommendation=recommendation, user_text=user_text)

@app.route("/submit", methods=["POST"])
def submit():
    user_message = request.form.get("message", "")

    if not user_message.strip():
        reply = "Ты ниче не ввел"
    else:
        reply = "Я получил твое сообщение"

    return render_template("result.html", user_message=user_message, reply=reply)



if __name__ == "__main__":
    app.run(debug=True)

